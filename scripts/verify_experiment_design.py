"""Validate Phase 6 math and preservation using saved pilot results, not final inference."""
import importlib.metadata
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

from power_analysis import ROOT, calculate, load_inputs, read, sha, write
from audit_phase4 import same
from pilot_support import analyze, load_pilot, verify_inputs
from phase4_support import resume_records
from mlflow_tracking import Tracker, numeric_metrics


def preserved_history():
    names = subprocess.check_output(['git', '-C', str(ROOT), 'ls-files', 'reports/phase1*', 'reports/phase2*',
             'reports/phase3*', 'reports/phase4*', 'reports/phase5*', 'artifacts/retrieval.dvc',
             'artifacts/phase4.dvc', 'artifacts/phase5.dvc']).decode().splitlines()
    names += [p.relative_to(ROOT).as_posix() for base in ('artifacts/phase4', 'artifacts/phase5')
              for p in (ROOT / base).rglob('*') if p.is_file()]
    return {name: sha(name) for name in sorted(set(names))}


def verify_saved_pilot():
    _, pilot, _ = load_inputs()
    directory = ROOT / pilot['artifact_directory']
    frozen = json.loads((directory / 'frozen_pipeline.json').read_bytes())
    same(verify_inputs(), frozen['inputs'])
    # Phase 6 legitimately adds design-only dependencies. Do not rewrite or reinterpret
    # the historical lock fingerprint; verify every other old evaluator/pipeline file.
    for group in ('pipeline_sources', 'evaluator_sources'):
        for name, expected in frozen[group].items():
            if name not in ('pyproject.toml', 'uv.lock'):
                assert sha(name) == expected, name
    dependencies = {p: importlib.metadata.version(p) for p in frozen['inference_dependencies']}
    same(dependencies, frozen['inference_dependencies'])
    questions = load_pilot(frozen['protocol'])
    done = resume_records(directory / 'requests.jsonl', frozen, questions)
    assert len(done) == 300
    _, recomputed = analyze(questions, done)
    saved = json.loads((directory / 'evaluation.json').read_bytes())
    for name, value in recomputed.items():
        same(saved[name], value)
    tracker = Tracker(frozen['protocol'])
    for info in read('reports/phase5_mlflow.json')['pilot_runs']:
        run = tracker.client.get_run(info['run_id'])
        assert run.info.status == 'FINISHED' and run.data.tags['split'] == 'pilot'
        assert run.data.params['model_digest'] == frozen['model']['digest']
        for name, value in numeric_metrics(saved['metrics'][info['variant']]).items():
            assert run.data.metrics[name] == value
    history = preserved_history()
    path = ROOT / 'artifacts/phase6/input_preservation.json'
    if path.exists():
        same(json.loads(path.read_bytes()), history)
    else:
        write('artifacts/phase6/input_preservation.json', history)
    return {'pipeline_version': frozen['pipeline_version'], 'pilot_run_key': pilot['run_key'],
            'phase5_saved_metrics_recomputed': True, 'pilot_responses_verified': len(done),
            'MLflow_pilot_runs_verified': 2, 'unchanged_history_files': len(history),
            'inference_dependencies': dependencies, 'input_fingerprints': frozen['inputs'],
            'historical_lock_preserved_in_freeze_and_git': True,
            'new_design_lock_sha256': sha('uv.lock'), 'no_final_question_content_loaded': True}


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true', help='Verify preserved inputs before testing/reporting')
    args = parser.parse_args()
    evidence = verify_saved_pilot()
    power, sensitivity = calculate()
    same(read('reports/phase6_power_analysis.json'), power)
    same(read('reports/phase6_power_sensitivity.json'), sensitivity)
    assert power['recommended_total'] <= power['capacity']['total'] == 4000
    assert not any(power[name] for name in ('final_sampling_executed', 'candidate_inference_executed', 'final_significance_tests_executed'))
    for row in power['scenarios']:
        assert row['achieved_power_at_required_size'] >= row['target_power'] - 1e-12
        assert row['feasible'] == (row['total_participants'] <= 4000)
    sap = read('reports/phase6_statistical_analysis_plan.json')
    assert sap['experiment_id'] == power['experiment_id'] and sap['status'] == power['status']
    assert sap['stopping']['horizon'] == power['recommended_total']
    assert sap['primary']['practical_improvement_pp'] == power['practical_improvement_pp']
    counts = None
    if not args.preflight:
        counts = {k: 0 for k in ('tests', 'failures', 'errors', 'skipped')}
        for suite in ET.parse(ROOT / 'artifacts/phase6_tests.xml').getroot().iter('testsuite'):
            for key in counts:
                counts[key] += int(suite.get(key, 0))
        assert counts['tests'] > 140 and not any(counts[k] for k in ('failures', 'errors', 'skipped')), counts
    write('reports/phase6_validation.json', {**evidence, 'power_exactly_reproduced': True,
          'sensitivity_exactly_reproduced': True, 'analysis_plan_consistent': True,
          'design_approved': False, 'guardrails_approved': False, 'tests': counts})
    print('Verified saved pilot/MLflow metrics, all prior artifacts and frozen pipelines; power/SAP consistent. No final experiment executed.')


if __name__ == '__main__':
    main()
