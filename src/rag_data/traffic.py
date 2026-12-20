"""Frozen final sampling and descriptive offline evaluation, separate from inference."""
from collections import Counter
import random

import numpy as np
from rag_data.serving import Question, assign, fingerprint
from rag_data.answer_eval import score


def manifest(questions, excluded_ids, provenance, git_commit, seed=42):
    if len(questions) != 4000 or Counter(q['type'] for q in questions) != {'bridge': 3196, 'comparison': 804}:
        raise ValueError('Candidate census differs from frozen 4000-question protocol')
    ids = {q['question_id'] for q in questions}
    if len(ids) != 4000 or ids & set(excluded_ids):
        raise ValueError('Duplicate candidate IDs or split contamination')
    ordered = sorted(questions, key=lambda q: q['question_id'])
    random.Random(seed).shuffle(ordered)
    rows = []
    for i, q in enumerate(ordered):
        user = f'o2-final-user-{i:04d}'
        request = Question(request_id=f'o2-final-primary-{i:04d}', user_id=user,
                           question_id=q['question_id'], question=q['question'])
        rows.append({**request.model_dump(), 'variant': assign(user, provenance['experiment_id'], provenance['salt'])})
    result = dict(schema_version=1, seed=seed, provenance=provenance, git_commit=git_commit,
                  sampling='ID sort; seed42 shuffle; full census without replacement', requests=rows)
    return {**result, 'manifest_hash': fingerprint(result)}


def validate_manifest(value, questions, excluded_ids, provenance, git_commit):
    if value != manifest(questions, excluded_ids, provenance, git_commit):
        raise ValueError('Frozen manifest differs from reproducible approved census')


def summarize(rows):
    n = len(rows)
    if not n:
        return {'assigned': 0}
    resolved = sum(r['resolved'] for r in rows)
    values = [r['end_to_end_latency_ms'] for r in rows if r.get('end_to_end_latency_ms') is not None]
    tokens = [r['total_tokens'] for r in rows if r.get('total_tokens') is not None]
    complete_tokens = sum(r.get('total_tokens') is not None and r.get('token_source') != 'partial' for r in rows)
    total_tokens = sum(tokens)
    def rate(status):
        return sum(r['status'] in status for r in rows) / n
    result = dict(assigned=n, completed=sum(r['status'] != 'not_exposed' for r in rows), resolved=resolved,
        resolution_rate=resolved / n, exact_match=sum(r['em'] for r in rows) / n,
        mean_f1=sum(r['f1'] for r in rows) / n, refusal_rate=rate({'refused'}),
        invalid_output_rate=rate({'invalid_output'}),
        error_rate=sum(r['status'] not in ('answered', 'refused', 'invalid_output') for r in rows) / n,
        mean_latency_ms=float(np.mean(values)) if values else None,
        median_latency_ms=float(np.median(values)) if values else None,
        p95_latency_ms=float(np.percentile(values, 95)) if values else None,
        mean_total_tokens=total_tokens / n if complete_tokens == n else None,
        observed_mean_total_tokens=float(np.mean(tokens)) if tokens else None,
        total_tokens=total_tokens, token_telemetry_n=len(tokens), complete_token_telemetry_n=complete_tokens,
        tokens_are_lower_bound=complete_tokens != n,
        tokens_per_resolved=total_tokens / resolved if resolved else None,
        seconds_per_resolved=sum(values) / 1000 / resolved if resolved else None,
        termination_reasons=dict(Counter(r.get('termination_reason') or r['status'] for r in rows)),
        budget_violations=sum(bool(r.get('budget_violations')) for r in rows),
        simulated_satisfaction='EM == 1 or F1 >= 0.8; not human feedback')
    for field in ('input_tokens', 'output_tokens', 'retrieval_calls', 'llm_calls'):
        known = [r[field] for r in rows if r.get(field) is not None]
        result[field] = {'observed_total': sum(known), 'reported_n': len(known),
                         'lower_bound': len(known) != n or field.endswith('tokens') and complete_tokens != n}
    return result


def analyze(records, questions):
    gold = {q['question_id']: q for q in questions}
    rows = []
    for record in records:
        original = record['original']
        rows.append(score({**original, **{k: v for k, v in record.items() if k != 'original'},
                           # Actual delivery costs never replace the original observation.
                           **{k: original.get(k) for k in ('input_tokens', 'output_tokens', 'total_tokens',
                               'retrieval_calls', 'llm_calls', 'end_to_end_latency_ms')}}, gold[record['question_id']]))
    metrics = {}
    for variant in ('all', 'A', 'B'):
        chosen = rows if variant == 'all' else [r for r in rows if r['variant'] == variant]
        metrics[variant] = {t: summarize(chosen if t == 'all' else [r for r in chosen if r['type'] == t])
                            for t in ('all', 'bridge', 'comparison')}
    return rows, metrics


def integrity(manifest_value, records):
    from scipy.stats import chisquare
    expected = manifest_value['requests']
    expected_ids = {r['request_id'] for r in expected}
    observed_ids = [r['request_id'] for r in records]
    if len(set(observed_ids)) != len(observed_ids) or set(observed_ids) != expected_ids:
        raise ValueError('Missing or duplicate primary observations')
    by_id = {r['request_id']: r for r in records}
    for row in expected:
        observed = by_id[row['request_id']]
        if any(row[k] != observed[k] for k in ('user_id', 'question_id', 'variant')):
            raise ValueError('Primary identity or assignment mismatch')
        if observed['pipeline_fingerprint'] != manifest_value['provenance']['pipeline_fingerprint']:
            raise ValueError('Primary pipeline mismatch')
        if observed.get('cache_hit') and not observed.get('duplicate_delivery'):
            raise ValueError('Primary cache exposure is not independent')
    counts = Counter(r['variant'] for r in expected)
    srm = chisquare([counts['A'], counts['B']], [len(expected) / 2] * 2)
    return dict(manifest_hash=manifest_value['manifest_hash'], n=len(expected), allocation=dict(counts),
                unique_primary_observations=True, assignments_verified=True, no_missing_assignments=True,
                srm_chi_square=float(srm.statistic), srm_p_value=float(srm.pvalue), srm_alpha=.001,
                srm_anomaly=bool(srm.pvalue < .001), final_outcome_significance_tests_executed=False,
                all_completed=all(r['status'] != 'not_exposed' for r in records))


def operational_abort(records, available_ram, disk_free, low_ram_seconds=0):
    if disk_free < 2 * 2**30 or available_ram < 512 * 2**20 and low_ram_seconds >= 60:
        return 'approved_resource_abort'
    for group in (records, [r for r in records if r['variant'] == 'A'], [r for r in records if r['variant'] == 'B']):
        if len(group) >= 100 and sum(r['status'] not in ('answered', 'refused', 'invalid_output') for r in group) / len(group) > .05:
            return 'approved_operational_error_rate_abort'
    return None
