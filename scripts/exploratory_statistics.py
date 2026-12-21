"""Exploratory (NON-confirmatory) run of the tests pre-registered in the frozen Phase 6 SAP.

The experiment is descriptive-only: the original run aborted on RAM, the replication reused 70
already-exposed questions and ran under an amended runtime. These results therefore cannot
support superiority, equivalence or a ship decision; the frozen decision (Keep_A) is unchanged.

Reads artifacts/phase8_v2/results.json (DVC) read-only and writes
reports/phase12_exploratory_statistics.json. No inference, no change to historical evidence.
"""
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import confint_proportions_2indep, proportion_confint, proportions_ztest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from final_experiment import save  # noqa: E402

RESULTS = 'artifacts/phase8_v2/results.json'
SAP = 'reports/phase6_statistical_analysis_plan.json'
OK_STATUSES = ('answered', 'refused', 'invalid_output')
ALPHA = 0.05
GUARD_ALPHA = ALPHA / 18
REPLICATES, BATCH, SEED = 20000, 500, 42


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def proportions(rows_a, rows_b, alpha=ALPHA):
    xa, na = sum(r['resolved'] for r in rows_a), len(rows_a)
    xb, nb = sum(r['resolved'] for r in rows_b), len(rows_b)
    z, p = proportions_ztest([xb, xa], [nb, na], alternative='two-sided')
    low, high = confint_proportions_2indep(xb, nb, xa, na, compare='diff', method='newcomb', alpha=alpha)
    pa, pb = xa / na, xb / nb
    return dict(n_A=na, n_B=nb, resolved_A=xa, resolved_B=xb, rate_A=pa, rate_B=pb,
                B_minus_A_pp=100 * (pb - pa), relative_improvement=(pb - pa) / pa if pa else None,
                z=float(z), two_sided_p=float(p), ci_level=1 - alpha,
                ci_B_minus_A_pp=[100 * float(low), 100 * float(high)],
                cohen_h=2 * math.asin(math.sqrt(pb)) - 2 * math.asin(math.sqrt(pa)))


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    diff = b.mean() - a.mean()
    t = diff / se
    p = 2 * stats.t.sf(abs(t), df)
    q = stats.t.ppf(1 - ALPHA / 2, df)
    return dict(mean_A=a.mean(), mean_B=b.mean(), B_minus_A=diff, t=t, df=df, two_sided_p=p,
                ci95_B_minus_A=[diff - q * se, diff + q * se])


def bootstrap(values, statistic, rng):
    values = np.asarray(values, float)
    out = []
    for start in range(0, REPLICATES, BATCH):
        size = min(BATCH, REPLICATES - start)
        sample = values[rng.integers(0, len(values), (size, len(values)))]
        out.append(statistic(sample))
    return np.concatenate(out)


def p95(sample):
    return np.percentile(sample, 95, axis=1)


def mean(sample):
    return sample.mean(axis=1)


def guardrails(rows_a, rows_b, limits, rng):
    lat_a = [r['end_to_end_latency_ms'] for r in rows_a]
    lat_b = [r['end_to_end_latency_ms'] for r in rows_b]
    tok_a = [r['total_tokens'] for r in rows_a]
    tok_b = [r['total_tokens'] for r in rows_b]
    boot = dict(p95_a=bootstrap(lat_a, p95, rng), p95_b=bootstrap(lat_b, p95, rng),
                tok_a=bootstrap(tok_a, mean, rng), tok_b=bootstrap(tok_b, mean, rng))
    q = (GUARD_ALPHA / 2, 1 - GUARD_ALPHA / 2)

    def interval(samples, observed, limit):
        low, high = (float(v) for v in np.quantile(samples, q))
        status = 'PASS' if high <= limit else 'FAIL' if low > limit else 'INCONCLUSIVE'
        return dict(observed=float(observed), lower=low, upper=high, limit=limit, status=status)

    err_a = sum(r['status'] not in OK_STATUSES for r in rows_a)
    err_b = sum(r['status'] not in OK_STATUSES for r in rows_b)
    cp = proportion_confint(err_b, len(rows_b), alpha=GUARD_ALPHA, method='beta')
    nw = confint_proportions_2indep(err_b, len(rows_b), err_a, len(rows_a), compare='diff',
                                    method='newcomb', alpha=GUARD_ALPHA)

    def bounded(observed, low, high, limit):
        status = 'PASS' if high <= limit else 'FAIL' if low > limit else 'INCONCLUSIVE'
        return dict(observed=observed, lower=float(low), upper=float(high), limit=limit, status=status)

    return {
        'B_p95_latency_ms': interval(boot['p95_b'], np.percentile(lat_b, 95), limits['b_p95_ms']),
        'p95_latency_ratio': interval(boot['p95_b'] / boot['p95_a'],
                                      np.percentile(lat_b, 95) / np.percentile(lat_a, 95), limits['p95_ratio']),
        'B_mean_tokens': interval(boot['tok_b'], np.mean(tok_b), limits['b_tokens']),
        'mean_token_ratio': interval(boot['tok_b'] / boot['tok_a'], np.mean(tok_b) / np.mean(tok_a),
                                     limits['token_ratio']),
        'B_operational_error_rate': bounded(err_b / len(rows_b), cp[0], cp[1], limits['error']),
        'operational_error_difference': bounded(err_b / len(rows_b) - err_a / len(rows_a), nw[0], nw[1],
                                                limits['error']),
    }


def main():
    rows = [r for r in json.loads((ROOT / RESULTS).read_bytes()) if r['primary']]
    if len(rows) != 4000:
        raise ValueError('Expected the 4,000 primary results')
    arm = {v: [r for r in rows if r['variant'] == v] for v in 'AB'}
    by_type = {(v, t): [r for r in arm[v] if r['type'] == t] for v in 'AB' for t in ('bridge', 'comparison')}

    primary = proportions(arm['A'], arm['B'])
    secondary = {'latency_ms': welch([r['end_to_end_latency_ms'] for r in arm['A']],
                                     [r['end_to_end_latency_ms'] for r in arm['B']]),
                 'total_tokens': welch([r['total_tokens'] for r in arm['A']], [r['total_tokens'] for r in arm['B']])}
    holm = multipletests([s['two_sided_p'] for s in secondary.values()], alpha=ALPHA, method='holm')[1]
    for s, adjusted in zip(secondary.values(), holm):
        s['holm_p'] = float(adjusted)

    subgroups = {}
    for t in ('bridge', 'comparison'):
        subgroups[t] = proportions(by_type[('A', t)], by_type[('B', t)])
        subgroups[t]['bonferroni_98_33_ci_pp'] = proportions(by_type[('A', t)], by_type[('B', t)],
                                                             alpha=ALPHA / 3)['ci_B_minus_A_pp']
    rate = {k: sum(r['resolved'] for r in v) / len(v) for k, v in by_type.items()}
    var = sum(rate[k] * (1 - rate[k]) / len(by_type[k]) for k in by_type)
    contrast = (rate[('B', 'comparison')] - rate[('A', 'comparison')]) - (rate[('B', 'bridge')] - rate[('A', 'bridge')])
    z = contrast / math.sqrt(var)
    interaction = dict(contrast_pp=100 * contrast, z=z, two_sided_p=2 * stats.norm.sf(abs(z)),
                       ci95_pp=[100 * (contrast - 1.959964 * math.sqrt(var)), 100 * (contrast + 1.959964 * math.sqrt(var))])
    family = multipletests([subgroups['bridge']['two_sided_p'], subgroups['comparison']['two_sided_p'],
                            interaction['two_sided_p']], alpha=ALPHA, method='holm')[1]
    subgroups['bridge']['holm_p'], subgroups['comparison']['holm_p'], interaction['holm_p'] = map(float, family)

    counts = [len(arm['A']), len(arm['B'])]
    chi = stats.chisquare(counts)
    limits = dict(b_p95_ms=5000, p95_ratio=2.0, b_tokens=3000, token_ratio=2.0, error=0.01)
    rng = np.random.default_rng(SEED)
    guard = {'overall': guardrails(arm['A'], arm['B'], limits, rng)}
    for t in ('bridge', 'comparison'):
        guard[t] = guardrails(by_type[('A', t)], by_type[('B', t)], limits, rng)

    result = dict(
        status='EXPLORATORY_NOT_CONFIRMATORY',
        why=('Original run aborted on RAM; replication reused 70 exposed questions under an amended runtime. '
             'The frozen SAP therefore bars confirmatory claims. These are the pre-registered computations, '
             'reported for transparency only.'),
        decision_unchanged='Keep_A (frozen fallback for invalid/inconclusive evidence)',
        sources={RESULTS: sha(RESULTS), SAP: sha(SAP)},
        primary_resolution_z_test=primary,
        practical_threshold_pp=5,
        secondary_welch=secondary,
        question_type=dict(subgroups=subgroups, interaction=interaction,
                           note='SAP gatekeeping: subgroup tests are only evaluated if the primary test rejects '
                                'with a positive effect. It did not, so all subgroup results are exploratory.'),
        srm=dict(counts=dict(A=counts[0], B=counts[1]), chi_square=float(chi.statistic),
                 p=float(chi.pvalue), alpha=0.001, anomaly=bool(chi.pvalue < 0.001)),
        guardrail_intervals=dict(method=f'bootstrap {REPLICATES} replicates seed {SEED}; Clopper-Pearson/Newcombe '
                                        'for errors; per-condition alpha 0.05/18', populations=guard),
    )
    save(ROOT / 'reports/phase12_exploratory_statistics.json', result)
    print(json.dumps({k: result[k] for k in ('primary_resolution_z_test', 'secondary_welch', 'srm')}, indent=1,
                     default=float))
    print(json.dumps({p: {k: v['status'] for k, v in g.items()} for p, g in guard.items()}, indent=1))
    print(json.dumps(result['question_type'], indent=1, default=float)[:2500])


if __name__ == '__main__':
    main()
