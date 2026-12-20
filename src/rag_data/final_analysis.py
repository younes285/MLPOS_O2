"""Descriptive-only final comparison; never performs outcome hypothesis tests."""
import copy


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def compare(summary, design, sap):
    if summary['status'] != 'complete' or not summary['integrity']['all_completed']:
        raise ValueError('A completed, audited dataset is required')
    arms = {v: copy.deepcopy(summary['metrics'][v]['all']) for v in ('A', 'B')}
    if sum(m['assigned'] for m in arms.values()) != design['sample']['total']:
        raise ValueError('Sample size does not match the frozen design')
    for m in arms.values():
        if m['completed'] != m['assigned'] or not 0 <= m['resolved'] <= m['assigned']:
            raise ValueError('Invalid assigned/completed/resolved counts')
    a, b = arms['A'], arms['B']
    observations = {}
    for population in ('all', 'bridge', 'comparison'):
        x, y = (summary['metrics'][v][population] for v in ('A', 'B'))
        checks = {}
        for name, observed, limit in (
            ('B_p95_latency_ms', y['p95_latency_ms'], design['guardrails']['latency_p95']['absolute_max']),
            ('p95_latency_ratio', ratio(y['p95_latency_ms'], x['p95_latency_ms']), design['guardrails']['latency_p95']['ratio_max']),
            ('B_mean_tokens', y['mean_total_tokens'], design['guardrails']['mean_total_tokens']['absolute_max']),
            ('mean_token_ratio', ratio(y['mean_total_tokens'], x['mean_total_tokens']), design['guardrails']['mean_total_tokens']['ratio_max']),
            ('B_operational_error_rate', y['error_rate'], design['guardrails']['operational_errors']['absolute_max']),
            ('operational_error_difference', y['error_rate']-x['error_rate'], design['guardrails']['operational_errors']['difference_B_minus_A_max']),
        ):
            checks[name] = dict(observed=observed, frozen_limit=limit,
                point_estimate_exceeds_limit=None if observed is None else observed > limit)
        observations[population] = checks
    return dict(experiment_id=summary['experiment_id'], evidence='descriptive_only',
        confirmatory_inference_valid=False,
        reason='Original resource abort and amended replication; latest authorized analysis retains descriptive-only status under the frozen SAP.',
        decision='Keep_A', decision_kind='operational_default_not_statistical_superiority',
        decision_rule=sap['decision_rules_not_applied']['Keep_A'],
        primary_p_value=None, outcome_significance_tests_performed=False,
        formal_guardrail_status='INCONCLUSIVE',
        formal_guardrail_reason='No confidence-bound tests performed; descriptive evidence cannot authorize shipping.',
        arms=arms, question_types={v:{t:summary['metrics'][v][t] for t in ('bridge','comparison')} for v in ('A','B')},
        differences=dict(resolution_percentage_points=100*(b['resolution_rate']-a['resolution_rate']),
            mean_latency_ratio=ratio(b['mean_latency_ms'],a['mean_latency_ms']),
            mean_tokens_ratio=ratio(b['mean_total_tokens'],a['mean_total_tokens']),
            tokens_per_resolution_ratio=ratio(b['tokens_per_resolved'],a['tokens_per_resolved']),
            seconds_per_resolution_ratio=ratio(b['seconds_per_resolved'],a['seconds_per_resolved'])),
        guardrail_point_estimates=observations,
        no_new_experimental_data=True, prior_70_results_excluded=True, untouched_holdout=False)
