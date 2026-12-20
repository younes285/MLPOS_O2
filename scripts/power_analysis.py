"""Reproducible Phase 6 planning; never loads candidates or invokes either RAG pipeline."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import statsmodels
from statsmodels.stats.proportion import proportion_confint
import yaml

from rag_data.experiment_design import (achieved_power, allocation_envelope, minimum_detectable_effect,
                                        sample_size, validate_config)


def read(path):
    return json.loads((ROOT / path).read_bytes())


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def write(path, value):
    target = ROOT / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def load_inputs():
    config = yaml.safe_load((ROOT / 'configs/ab_experiment.yaml').read_text(encoding='utf-8'))
    pilot = read('reports/phase5_evaluation.json')
    capacity = read('reports/dataset_summary.json')['splits']['candidate_pool']
    validate_config(config, capacity['count'])
    if config['sample']['population_types'] != capacity['types']:
        raise ValueError('Candidate type metadata changed')
    frozen = read('reports/phase5_frozen_configurations.json')
    expected = config['frozen_pipelines']
    if (expected['pipeline_version'] != frozen['pipeline_version']
            or expected['model_digest'] != frozen['model']['digest']
            or expected['dataset_fingerprint'] != frozen['inputs']['dataset_sha256']):
        raise ValueError('Design references incompatible frozen pipelines')
    if any(sha(name) != value for name, value in frozen['pipeline_sources'].items()):
        raise ValueError('A frozen pipeline source/configuration changed')
    a, b = (pilot['metrics'][v]['all'] for v in 'AB')
    if a['n'] != 150 or b['n'] != 150:
        raise ValueError('Expected the validated 150-question pilot per variant')
    return config, pilot, frozen


def runtime_plan(config, pilot, frozen):
    total = config['sample']['total']
    a, b = (pilot['metrics'][v]['all'] for v in 'AB')
    seconds = total / 2 * (a['end_to_end_latency_ms']['mean'] + b['end_to_end_latency_ms']['mean']) / 1000
    tokens = total / 2 * (a['mean_total_tokens'] + b['mean_total_tokens'])
    telemetry = read('reports/phase5_telemetry.json')
    directory = ROOT / pilot['artifact_directory']
    sizes = {}
    fields = ('answer', 'citations', 'cited_document_ids', 'status', 'input_tokens', 'output_tokens',
              'total_tokens', 'token_source', 'end_to_end_latency_ms', 'retrieval_latency_ms',
              'generation_latency_ms', 'retrieval_calls', 'llm_calls', 'prompt_version')
    for variant in 'AB':
        predictions = json.loads((directory / f'predictions_{variant}.json').read_bytes())
        payloads = [{'variant': variant, 'question_id': r['question_id'],
                     'pipeline_fingerprint': frozen['pipeline_version'], 'model_digest': frozen['model']['digest'],
                     'dataset_fingerprint': frozen['inputs']['dataset_sha256'],
                     'original': {name: r[name] for name in fields}} for r in predictions]
        sizes[variant] = sum(len(json.dumps(p, ensure_ascii=False, separators=(',', ':')).encode()) for p in payloads) / len(payloads)
    return {'independent_inference_requests': total, 'expected_A_requests': total / 2, 'expected_B_requests': total / 2,
            'expected_model_calls': total / 2 * (a['mean_llm_calls'] + b['mean_llm_calls']),
            'expected_search_calls': total / 2 * (a['mean_retrieval_calls'] + b['mean_retrieval_calls']),
            'pilot_mean_projection_seconds': seconds, 'pilot_mean_projection_hours': seconds / 3600,
            'expected_sequential_requests_per_second': total / seconds,
            'observed_token_projection_lower_bound': tokens,
            'B_pilot_partial_token_requests': telemetry['variants']['B']['partial_or_missing_token_requests'],
            'runtime_stress_factor_assumption': 1.5, 'stress_scenario_hours': seconds * 1.5 / 3600,
            'serialized_original_response_bytes_per_variant': sizes,
            'serialized_cache_payload_estimate_bytes': total / 2 * sum(sizes.values()),
            'storage_overhead_factor_assumption': 2,
            'cache_storage_with_assumed_overhead_bytes': total * sum(sizes.values()),
            'cache_size_exclusions': ['trajectory blobs', 'database indexes beyond assumed factor', 'filesystem allocation', 'compression'],
            'notes': 'Planning estimates, not measured final performance or confidence bounds. No cache, users or candidate sample was created.'}


def calculate():
    c, pilot, frozen = load_inputs()
    a, b = (pilot['metrics'][v]['all'] for v in 'AB')
    baseline, observed = a['resolved'] / a['n'], b['resolved'] / b['n'] - a['resolved'] / a['n']
    alpha, target, capacity = c['primary']['alpha'], c['primary']['target_power'], c['sample']['capacity']
    effects = [(f'mde_{p}pp', p / 100) for p in (2, 3, 4, 5, 8, 10)]
    effects.append(('observed_pilot_difference', observed))
    scenarios = [dict(scenario=name, **sample_size(baseline, delta, alpha, target, capacity)) for name, delta in effects]
    sensitivity90 = [dict(scenario=name, **sample_size(baseline, delta, alpha, 0.9, capacity)) for name, delta in effects]
    balanced_n = capacity // 2
    envelope = allocation_envelope(capacity)
    endpoints = [(envelope['lower_arm_count'], envelope['upper_arm_count']),
                 (envelope['upper_arm_count'], envelope['lower_arm_count'])]
    practical = c['primary']['practical_improvement']
    lower, upper = map(float, proportion_confint(a['resolved'], a['n'], alpha=.05, method='wilson'))
    baseline_sensitivity = [{'baseline_rate': p,
        'required_n_at_5pp': sample_size(p, practical, alpha, target, capacity)['total_participants'],
        'power_at_capacity_5pp': achieved_power(p, practical, balanced_n, capacity - balanced_n, alpha),
        'mde_at_capacity_80': minimum_detectable_effect(p, balanced_n, capacity - balanced_n, alpha, target)}
        for p in (lower, baseline, upper)]
    result = {'experiment_id': c['experiment_id'], 'status': c['status'], 'statsmodels_version': statsmodels.__version__,
        'alpha': alpha, 'confidence_level': .95, 'target_power': target,
        'pilot': {'n_per_variant': a['n'], 'A_resolved': a['resolved'], 'B_resolved': b['resolved'],
                  'baseline_rate': baseline, 'treatment_rate': b['resolved'] / b['n'],
                  'observed_difference': observed, 'observed_difference_pp': 100 * observed,
                  'baseline_marginal_wilson_95': [lower, upper],
                  'uncertainty_note': 'Paired pilot estimates are uncertain. This marginal baseline interval is not an independent-arm CI/test of the paired pilot difference.'},
        'method': {'primary': 'Statsmodels power_proportions_2indep, pooled null and unpooled alternative variances; two-sided normal approximation; root solve and round up',
                   'closed_formula': '(z_(1-alpha/2)*sqrt(2*pbar*(1-pbar)) + z_power*sqrt(pA*(1-pA)+pB*(1-pB)))^2 / delta^2',
                   'closed_formula_limitation': 'Positive alternative approximation omits opposite rejection tail. Reported exact integer size uses both normal tails in Statsmodels.',
                   'cross_check': 'NormalIndPower with Cohen h arcsine effect; a different variance-stabilized approximation, not identical sample sizes'},
        'scenarios': scenarios,
        'capacity': {'total': capacity, 'balanced_per_arm': balanced_n,
                     'mde_80': minimum_detectable_effect(baseline, balanced_n, capacity - balanced_n, alpha, target),
                     'mde_90': minimum_detectable_effect(baseline, balanced_n, capacity - balanced_n, alpha, .9),
                     'observed_difference_power': achieved_power(baseline, observed, balanced_n, capacity - balanced_n, alpha),
                     'practical_5pp_power': achieved_power(baseline, practical, balanced_n, capacity - balanced_n, alpha)},
        'allocation': {**envelope,
            'worst_endpoint_power_5pp': min(achieved_power(baseline, practical, na, nb, alpha) for na, nb in endpoints),
            'worst_endpoint_power_observed': min(achieved_power(baseline, observed, na, nb, alpha) for na, nb in endpoints),
            'worst_endpoint_mde_80': max(minimum_detectable_effect(baseline, na, nb, alpha, target) for na, nb in endpoints)},
        'recommended_total': c['sample']['total'], 'practical_improvement_pp': 100 * practical,
        'runtime': runtime_plan(c, pilot, frozen),
        'provenance': {'phase5_commit': c['frozen_pipelines']['approved_publication_commit'],
                       'pilot_run_key': pilot['run_key'], 'pipeline_version': frozen['pipeline_version'],
                       'config_sha256': sha('configs/ab_experiment.yaml'),
                       'pilot_summary_sha256': sha('reports/phase5_evaluation.json'),
                       'pilot_freeze_sha256': sha('reports/phase5_frozen_configurations.json')},
        'final_sampling_executed': False, 'candidate_inference_executed': False,
        'final_significance_tests_executed': False}
    return result, {'experiment_id': c['experiment_id'], 'sensitivity_90_power': sensitivity90,
                    'baseline_wilson_sensitivity': baseline_sensitivity,
                    'assumptions': 'Normal approximation, independent Bernoulli planning model, uncertain pilot baseline; no final experiment data used.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true', help='Recompute and compare saved outputs without overwriting them')
    args = parser.parse_args()
    power, sensitivity = calculate()
    if args.check:
        if read('reports/phase6_power_analysis.json') != power or read('reports/phase6_power_sensitivity.json') != sensitivity:
            raise ValueError('Saved planning results do not match reproducible calculations')
        print('Power and sensitivity calculations exactly reproduced.')
    else:
        write('reports/phase6_power_analysis.json', power)
        write('reports/phase6_power_sensitivity.json', sensitivity)
        for row in power['scenarios']:
            print(f"{row['improvement_pp']:.4f}pp: {row['participants_per_variant']} per variant, "
                  f"{row['total_participants']} total; feasible={row['feasible']}; power@4000={row['power_at_capacity']:.4f}")


if __name__ == '__main__':
    main()
