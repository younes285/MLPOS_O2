"""Phase 6 planning math only: no assignment, sampling, inference or final hypothesis tests."""
import math

import numpy as np
from scipy.optimize import brentq
from scipy.stats import binom, norm
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import power_proportions_2indep, proportion_effectsize


def probability(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value < 1:
        raise ValueError(f'{name} must be finite and strictly between zero and one')


def integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')


def parameters(baseline, improvement, alpha):
    probability(baseline, 'baseline')
    probability(alpha, 'alpha')
    if (isinstance(improvement, bool) or not isinstance(improvement, (int, float))
            or not math.isfinite(improvement) or improvement <= 0 or baseline + improvement <= baseline
            or baseline + improvement >= 1):
        raise ValueError('improvement must be positive with treatment probability below one')


def achieved_power(baseline, improvement, n_a, n_b, alpha=0.05):
    parameters(baseline, improvement, alpha)
    integer(n_a, 'n_a', 2)
    integer(n_b, 'n_b', 2)
    # Statsmodels group1 is B; prop2 is A; ratio is n_A/n_B.
    return float(power_proportions_2indep(improvement, baseline, n_b, ratio=n_a / n_b,
                                        alpha=alpha, alternative='two-sided', return_results=False))


def normal_formula(baseline, improvement, alpha=0.05, target_power=0.8):
    """Equal-arm closed approximation, positive alternative; opposite rejection tail is omitted.

    n = [z_(1-alpha/2)*sqrt(2*pbar*(1-pbar))
         + z_power*sqrt(pA*(1-pA)+pB*(1-pB))]^2 / delta^2.
    """
    parameters(baseline, improvement, alpha)
    probability(target_power, 'target_power')
    if target_power <= 0.5:
        raise ValueError('target_power must exceed 0.5 for sample-size planning')
    treatment, pooled = baseline + improvement, baseline + improvement / 2
    numerator = (norm.ppf(1 - alpha / 2) * math.sqrt(2 * pooled * (1 - pooled))
                 + norm.ppf(target_power) * math.sqrt(baseline * (1 - baseline) + treatment * (1 - treatment)))
    return float(numerator ** 2 / improvement ** 2)


def sample_size(baseline, improvement, alpha=0.05, target_power=0.8, capacity=4000):
    parameters(baseline, improvement, alpha)
    probability(target_power, 'target_power')
    integer(capacity, 'capacity', 4)
    if target_power <= 0.5:
        raise ValueError('target_power must exceed 0.5')
    upper = max(4.0, normal_formula(baseline, improvement, alpha, target_power) * 2)
    objective = lambda n: float(power_proportions_2indep(improvement, baseline, n, ratio=1,
                              alpha=alpha, alternative='two-sided', return_results=False)) - target_power
    while objective(upper) < 0:
        upper *= 2
    root = brentq(objective, 2.0, upper) if objective(2.0) < 0 else 2.0
    n = math.ceil(root)
    # Integer minimality, robust to roots lying within numerical epsilon of an integer.
    while achieved_power(baseline, improvement, n, n, alpha) + 1e-12 < target_power:
        n += 1
    while n > 2 and achieved_power(baseline, improvement, n - 1, n - 1, alpha) >= target_power:
        n -= 1
    h = abs(float(proportion_effectsize(baseline + improvement, baseline)))
    arcsine = float(NormalIndPower().solve_power(h, alpha=alpha, power=target_power, ratio=1,
                                                alternative='two-sided'))
    return {'baseline_rate': baseline, 'treatment_rate': baseline + improvement,
            'improvement': improvement, 'improvement_pp': 100 * improvement, 'target_power': target_power,
            'participants_per_variant': n, 'total_participants': 2 * n,
            'achieved_power_at_required_size': achieved_power(baseline, improvement, n, n, alpha),
            'feasible': 2 * n <= capacity, 'capacity': capacity,
            'power_at_capacity': achieved_power(baseline, improvement, capacity // 2, capacity - capacity // 2, alpha),
            'normal_formula_n_unrounded': normal_formula(baseline, improvement, alpha, target_power),
            'normal_formula_n_rounded': math.ceil(normal_formula(baseline, improvement, alpha, target_power)),
            'cohen_h': h, 'arcsine_sensitivity_n_per_variant': math.ceil(arcsine)}


def minimum_detectable_effect(baseline, n_a, n_b, alpha=0.05, target_power=0.8):
    probability(baseline, 'baseline')
    probability(alpha, 'alpha')
    probability(target_power, 'target_power')
    integer(n_a, 'n_a', 2)
    integer(n_b, 'n_b', 2)
    if target_power <= 0.5:
        raise ValueError('target_power must exceed 0.5')
    upper = 1 - baseline - 1e-9
    if achieved_power(baseline, upper, n_a, n_b, alpha) < target_power:
        return None
    return float(brentq(lambda d: achieved_power(baseline, d, n_a, n_b, alpha) - target_power, 1e-10, upper))


def allocation_envelope(total, coverage=0.99):
    integer(total, 'total', 4)
    probability(coverage, 'coverage')
    lower = int(binom.ppf((1 - coverage) / 2, total, 0.5))
    upper = int(binom.ppf(1 - (1 - coverage) / 2, total, 0.5))
    return {'total': total, 'coverage': coverage, 'expected_per_arm': total / 2,
            'lower_arm_count': lower, 'upper_arm_count': upper,
            'actual_interval_probability': float(binom.cdf(upper, total, 0.5) - binom.cdf(lower - 1, total, 0.5))}


def cost_proxies(total_tokens, elapsed_seconds, resolved, token_counts_complete=True):
    integer(total_tokens, 'total_tokens', 0)
    integer(resolved, 'resolved', 0)
    if (isinstance(elapsed_seconds, bool) or not isinstance(elapsed_seconds, (int, float))
            or not math.isfinite(elapsed_seconds) or elapsed_seconds < 0):
        raise ValueError('elapsed_seconds must be finite and nonnegative')
    return {'tokens_per_resolved': total_tokens / resolved if resolved else None,
            'seconds_per_resolved': elapsed_seconds / resolved if resolved else None,
            'undefined_reason': None if resolved else 'zero_resolved_questions',
            'token_proxy_is_lower_bound': not token_counts_complete, 'monetary_cost_claimed': False}


def incremental_tokens(a_tokens, b_tokens, a_resolved, b_resolved):
    for value, name in ((a_tokens, 'a_tokens'), (b_tokens, 'b_tokens'),
                        (a_resolved, 'a_resolved'), (b_resolved, 'b_resolved')):
        integer(value, name, 0)
    extra = b_resolved - a_resolved
    return (b_tokens - a_tokens) / extra if extra > 0 else None


def validate_config(c, available_capacity):
    integer(available_capacity, 'available_capacity', 4)
    if c['experiment_id'] != 'o2_rag_ab_v1' or c['status'] != 'proposed_requires_user_approval':
        raise ValueError('Experiment ID/status must identify the proposed O2 design')
    if c['allocation'] != {'A': 0.5, 'B': 0.5} or c['randomization_unit'] != 'user_id':
        raise ValueError('The approved design requires 50/50 user randomization')
    if c['analysis_unit'] != 'one_unique_question_per_unique_user':
        raise ValueError('Independent unique question/user units required')
    if c['primary']['resolution_rule'] != 'EM == 1 or F1 >= 0.8':
        raise ValueError('Resolution rule must remain unchanged')
    if c['primary']['alpha'] != 0.05 or c['primary']['confidence_level'] != 0.95 or c['primary']['target_power'] != 0.8:
        raise ValueError('Required primary statistical parameters changed')
    if c['primary']['alternative'] != 'two-sided':
        raise ValueError('Two-sided test required')
    integer(c['sample']['total'], 'sample.total', 4)
    if c['sample']['total'] > available_capacity or c['sample']['capacity'] != available_capacity:
        raise ValueError('Sample exceeds the actual independent dataset capacity')
    if c['sample']['source'] != 'candidate_pool' or sum(c['sample']['population_types'].values()) != available_capacity:
        raise ValueError('Candidate population metadata is incompatible')
    if c['sample']['replacement'] or c['sample']['repeat_users'] or c['sample']['repeat_questions']:
        raise ValueError('No replacement or repeated primary units permitted')
    if c['approval']['guardrails_approved'] or c['approval']['design_approved']:
        raise ValueError('User approval has not yet been granted; do not self-approve')
    if c['approval']['final_sampling_authorized'] or c['approval']['final_inference_authorized']:
        raise ValueError('Phase 6 cannot authorize final sampling or inference')
    probability(c['primary']['practical_improvement'], 'practical_improvement')
    for key in ('latency_p95', 'mean_total_tokens'):
        if c['guardrails'][key]['absolute_max'] <= 0 or c['guardrails'][key]['ratio_max'] <= 0:
            raise ValueError('Resource limits must be positive')
    probability(c['guardrails']['operational_errors']['absolute_max'], 'error_limit')
    if c['stopping']['mode'] != 'fixed_horizon' or c['stopping']['early_success_stopping']:
        raise ValueError('Fixed-horizon experiment with no efficacy peeking required')
    return True
