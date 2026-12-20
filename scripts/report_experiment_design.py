"""Render the proposed experiment design and a standalone planning chart from actual inputs."""
import json
import os

from power_analysis import ROOT, load_inputs, read


def main():
    c, pilot, frozen = load_inputs()
    power, sensitivity = read('reports/phase6_power_analysis.json'), read('reports/phase6_power_sensitivity.json')
    validation = read('reports/phase6_validation.json')
    if validation['tests'] is None or validation['tests']['failures'] or validation['tests']['errors'] or validation['tests']['skipped']:
        raise ValueError('Full successful validation is required before reporting Phase6 completion')
    a, b = (pilot['metrics'][v]['all'] for v in 'AB')
    cap, allocation, runtime = power['capacity'], power['allocation'], power['runtime']
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from rag_data.experiment_design import achieved_power
    deltas = np.linspace(.01, .105, 100)
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(deltas * 100, [achieved_power(.38, float(d), 2000, 2000) for d in deltas], label='4,000 units, ~2,000 per arm')
    axis.axhline(.8, color='gray', linestyle='--', label='80% target')
    axis.axvline(cap['mde_80'] * 100, color='#d97706', linestyle=':', label=f"80% MDE {cap['mde_80'] * 100:.2f} pp")
    axis.scatter([power['pilot']['observed_difference_pp']], [cap['observed_difference_power']], color='#b91c1c',
                 label='Uncertain pilot difference')
    axis.set(xlabel='True improvement B − A (percentage points)', ylabel='Approximate two-sided test power',
             title='Experiment capacity limits: baseline A = 38%, α = 0.05', ylim=(0, 1.03))
    axis.grid(alpha=.2)
    axis.legend(loc='lower right', fontsize=8)
    figure.tight_layout()
    figure.savefig(ROOT / 'reports/phase6_power_curve.png', dpi=150)
    plt.close(figure)
    out = ['# Phase 6: Proposed O2 A/B experiment design and power analysis', '',
        '**Status: design complete for review; not approved for execution.** Phase7 requires explicit user approval',
        'of this design and its guardrails. No final sampling, assignment, router, cache, traffic, candidate inference,',
        'final significance test or deployment decision was implemented or executed.', '',
        '## Verified baseline and pilot inputs', '',
        'Phase5 is complete and published at `c20494c414dc94479a23538efd4cc76d940f55c6`.',
        f"Recomputed all {validation['pilot_responses_verified']} saved pilot responses and checked MLflow run metrics,",
        f"frozen sources, data/vector fingerprints and {validation['unchanged_history_files']} historical artifact hashes.",
        'Adding Statsmodels0.14.6 and Patsy changes the design environment/lock only. The six inference library versions,',
        'both models/configurations, prompts, scorer and shared hybrid K=8 retriever remain unchanged. The historical',
        'Phase5 lock hash remains in its immutable freeze/Git history; it is not rewritten to pretend design dependencies',
        'were present during pilot inference.', '',
        f"Frozen pipeline version `{frozen['pipeline_version']}`; dataset `{frozen['inputs']['dataset_sha256']}`.",
        f"Model `{frozen['model']['model']}`, digest `{frozen['model']['digest']}`.", '',
        '| Pilot metric | A | B |', '| --- | ---: | ---: |',
        f"| Questions per variant | {a['n']} | {b['n']} |",
        f"| Resolved | {a['resolved']} / 150 | {b['resolved']} / 150 |",
        f"| Resolution | {100*a['resolution_rate']:.4f}% | {100*b['resolution_rate']:.4f}% |",
        f"| p95 end-to-end latency | {a['end_to_end_latency_ms']['p95']:.2f} ms | {b['end_to_end_latency_ms']['p95']:.2f} ms |",
        f"| Observed tokens/question | {a['mean_total_tokens']:.2f} | ≥{b['mean_total_tokens']:.2f} |",
        f"| Operational errors | {a['error_rate']*100:.4f}% | {b['error_rate']*100:.4f}% |", '',
        'The pilot is paired (both pipelines answer each of150 questions). Its observed difference is',
        f"**{power['pilot']['observed_difference_pp']:.4f} percentage points**, uncertain rather than an established effect.",
        'One B HTTP500 response has partial tokens; observed B token sums/ratios are lower bounds, not zero-filled',
        'complete costs. Invalid output and that service error both remain unresolved in the pilot denominator.',
        f"The marginal Wilson95% interval for the pilot A rate is {power['pilot']['baseline_marginal_wilson_95'][0]:.4f}–"
        f"{power['pilot']['baseline_marginal_wilson_95'][1]:.4f}; this is not a test or independent-arm CI of the paired pilot difference.", '',
        '## Experiment definition and primary endpoint', '',
        '`o2_rag_ab_v1`: A=Classic RAG, B=Agentic RAG, allocation50/50. Randomize on `user_id`; one unique',
        'simulated user receives one unique question in exactly one variant. The primary denominator is all eligible',
        'assigned questions. Resolution stays `EM == 1 or F1 >= 0.8`; refusals, invalid output, timeouts, operational',
        'failures and explicitly lost results are unresolved. No outcome-dependent exclusions or failure replacement.', '',
        'H0: pB=pA; H1: pB≠pA. Future primary test: two-sided pooled two-proportion z-test, α=.05,',
        '95% Newcombe risk-difference CI, target power80%. Report percentage-point and relative improvement,',
        'p-value, group sizes and Cohen h. A statistically significant negative effect cannot recommend B.',
        '**Proposed practical minimum: +5 percentage points**, five additional resolutions per100 questions to justify',
        'the agent’s substantial resource overhead. This is a stakeholder policy proposal requiring approval, not a',
        'threshold estimated to match the observed +2.67-point gain. Practical and statistical significance are separate.', '',
        '## Reproducible power analysis', '',
        'Main method: Statsmodels `power_proportions_2indep`, pooled null and unpooled alternative variances,',
        'both normal rejection tails. Solve continuously, round up and verify integer minimality. Equal-arm cross-check:', '',
        '```text',
        'pB = pA + delta; pbar = (pA+pB)/2',
        'n_per_arm ≈ [z_(1-alpha/2)*sqrt(2*pbar*(1-pbar))',
        '            + z_power*sqrt(pA*(1-pA)+pB*(1-pB))]^2 / delta^2', '```', '',
        'The closed formula approximates the positive alternative by omitting the tiny opposite tail. A separate',
        'Cohen-h/NormalIndPower arcsine calculation is retained as a different approximation, not used to cherry-pick',
        'a smaller sample. Planning assumes independent Bernoulli units and normal approximation, not exact finite-sample power.', '',
        '| Improvement | A baseline | Expected B | Target power | Per variant | Total | Feasible ≤4,000? | Power at4,000 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |']
    for r in power['scenarios']:
        out.append(f"| {r['improvement_pp']:.4f} pp | {r['baseline_rate']:.2%} | {r['treatment_rate']:.4%} | "
                   f"{r['target_power']:.0%} | {r['participants_per_variant']:,} | {r['total_participants']:,} | "
                   f"{'yes' if r['feasible'] else 'no'} | {r['power_at_capacity']:.6%} |")
    out += ['', '![Power versus effect at the available capacity](phase6_power_curve.png)', '',
        f"With4,000 independent units (~2,000 each), the80% MDE is **{cap['mde_80']*100:.4f} pp**; the90% MDE is "
        f"{cap['mde_90']*100:.4f} pp. Power for the observed pilot difference is only **{cap['observed_difference_power']:.2%}**.",
        'The2,3,4-point scenarios all exceed capacity at80% power. Do not manufacture more observations by',
        'repeating cached questions, assigning duplicate users, counting both pilot responses as independent, or',
        'treating the final design as4,000 observations per arm.', '',
        '## Recommended horizon, allocation variation and sensitivity', '',
        '**Recommend all4,000 available candidates**, one exposure each, without replacement. This is4,000 total',
        'inference requests, not8,000. At the proposed5-point effect, balanced power is',
        f"{cap['practical_5pp_power']:.4%}, above80% but slightly below90%. It does not solve the underpowered pilot-sized gain.",
        'Failures stay in the denominator, so there is no post-hoc sample-size inflation or replacement to compensate for errors.', '',
        f"Independent50/50 hash assignments have a99% binomial planning interval of {allocation['lower_arm_count']}–"
        f"{allocation['upper_arm_count']} users in either arm (actual coverage {allocation['actual_interval_probability']:.4%}).",
        f"At its two endpoints the worst5-point power is {allocation['worst_endpoint_power_5pp']:.4%}; worst80% MDE "
        f"{allocation['worst_endpoint_mde_80']*100:.4f} pp. Use actual counts later; never rehash to obtain balance.", '',
        '| Baseline sensitivity | Total needed for5pp/80% | Power at4,000/5pp | MDE at4,000/80% |',
        '| ---: | ---: | ---: | ---: |']
    for r in sensitivity['baseline_wilson_sensitivity']:
        out.append(f"| {r['baseline_rate']:.4%} | {r['required_n_at_5pp']:,} | {r['power_at_capacity_5pp']:.4%} | {100*r['mde_at_capacity_80']:.4f} pp |")
    out += ['', '| Improvement | Per variant for90% | Total for90% | Feasible? |', '| ---: | ---: | ---: | --- |']
    for r in sensitivity['sensitivity_90_power']:
        out.append(f"| {r['improvement_pp']:.4f} pp | {r['participants_per_variant']:,} | {r['total_participants']:,} | {'yes' if r['feasible'] else 'no'} |")
    out += ['', 'The4,000 count is the maximum from the existing dataset manifest. Unique IDs prevent repeated-unit',
        'pseudo-replication but cannot prove semantic independence across related Wikipedia topics/documents.',
        'Before future assignment, audit duplicate IDs and duplicate canonical question text; if true independent',
        'capacity is smaller, amend/reapprove sample size and power before exposure rather than silently claiming4,000.', '',
        '## Sampling and sticky-assignment specification, not execution', '',
        'Use the full3,196 bridge/804 comparison candidate population, seed42, a stable-ID starting order and a',
        'seeded permutation. Generate one future unique user per shuffled question, independently of ground truth',
        'and expected variant correctness. No question IDs were sampled or user IDs generated in this phase.',
        'Hash UTF-8 `experiment_id|assignment_salt|user_id` with SHA-256; interpret its first8 bytes as unsigned',
        'big-endian, A below2^63 and B otherwise. Freeze salt `o2_rag_ab_v1_seed42`; do not vary it after seeing',
        'balance or outcomes. Future code must verify repeat users keep their original assignment. Type labels',
        'may audit sampling/analysis but must not influence the hash or serve as a real-world routing oracle.', '',
        '## Proposed resource guardrails—not approved', '',
        '| Metric for B | Absolute limit | Relative limit | Pilot point context only |', '| --- | --- | --- | --- |',
        f"| p95 latency | ≤5,000ms | B/A≤2 | B={b['end_to_end_latency_ms']['p95']:.2f}ms; ratio={b['end_to_end_latency_ms']['p95']/a['end_to_end_latency_ms']['p95']:.3f} |",
        f"| Mean total tokens/assigned question | ≤3,000 | B/A≤2 | B≥{b['mean_total_tokens']:.2f}; ratio≥{b['mean_total_tokens']/a['mean_total_tokens']:.3f} |",
        f"| Operational error rate | ≤1% | B−A≤1pp | B={b['error_rate']:.4%}; A={a['error_rate']:.4%} |", '',
        'Rationale: a proposed interactive5-second tail budget, no more than doubling control resource use, and',
        'a3,000-token average ceiling. These are transparent policy choices pending stakeholder approval. Pilot',
        'B’s latency and observed lower-bound token point values exceed them; they were not relaxed to force B to pass.',
        'The pilot is not a formal final guardrail test, and its partial token telemetry cannot establish a pass.', '',
        'For final complete data, bootstrap independent units within each arm (and arm/type for subgroups),20,000',
        'replicates, seed42. Evaluate B’s absolute quantities and B/A ratios directly. Use Clopper-Pearson for B',
        'operational-error rate and Newcombe for its B−A difference. Apply Bonferroni across18 conditions',
        '(six each overall/bridge/comparison): marginal two-sided confidence1−.05/18; bootstrap tails.05/36 and',
        '1−.05/36. Family confidence is nominal95%; bootstrap tail coverage remains approximate.', '',
        '**Pass:** all relevant upper bounds satisfy approved limits and telemetry/integrity are complete.',
        '**Fail:** any relevant lower bound exceeds its limit. **Inconclusive:** a bound crosses a limit, required',
        'telemetry/ratio denominator is missing, or integrity/approval fails. Inconclusive cannot authorize shipping.',
        'Retain actual returned timeout/error latencies; absent terminal times remain unknown/censored, not fast',
        'successes. Do not drop errors, fill unknown tokens with zero or use complete cases to establish a pass.', '',
        '## Future statistical analysis and integrity plan', '',
        'The machine-readable `phase6_statistical_analysis_plan.json` specifies all tests and edge cases.',
        'Two-sided Welch tests compare **mean** latency and tokens, with mean-difference CIs and Holm correction',
        'within those two secondary exploratory tests. Welch does not testp95 and is not the tail guardrail.',
        'The final SRM audit uses chi-square against50/50, df1, α=.001. Audit unique user/question IDs, duplicate',
        'and missing exposures, sticky assignment, exact manifest/result linkage, configuration fingerprints and',
        'split non-overlap. An SRM or provenance failure invalidates interpretation; never delete rows to fix it.', '',
        'Predefine bridge and comparison analyses. Report sample sizes, rates, risk differences, ordinary95%',
        'descriptive CIs, resource consumption and adjusted inference. Primary efficacy is the first-stage test;',
        'only after positive primary rejection test the two subgroup effects plus a risk-difference interaction',
        'using Holm at family.05. Interaction is (RDcomparison−RDbridge), with four-cell binomial variance.',
        'Also report Bonferroni98.3333% simultaneous subgroup/interaction CIs for confirmatory decisions.',
        'Without passing the primary gate, subtype results remain exploratory and need a new confirmatory study.',
        'One significant subgroup and one nonsignificant subgroup do not by themselves establish heterogeneity.', '',
        '## Cost, caching and checkpoint protocol', '',
        '`cost_per_resolution = total_original_inference_cost / resolved_questions`. Use measured total tokens',
        'and execution seconds as separate computational proxies. Include failed-request work. Zero resolutions',
        'make ratios undefined, not zero. Incremental tokens=(tokensB−tokensA)/(resolvedB−resolvedA) only for a',
        'positive denominator. Partial tokens imply lower bounds; no API prices or electricity costs are invented.',
        'Proposed B/A tokens-per-resolution and time-per-resolution ceilings are both2, in addition to guardrails.', '',
        'Future cache keys include variant, question ID, pipeline fingerprint, model digest and dataset fingerprint.',
        'Keep original answer/citations/status, actual token completeness, uncached/retrieval/generation latency',
        'and provenance immutable. Store replay latency and actual replay computation separately; a replay with',
        'no model call uses no new model tokens but still has lookup overhead. Replays never become independent',
        'primary observations or overwrite original failures. Preserve a failure/tombstone instead of silently replacing it.',
        'No router, answer cache or traffic simulator is implemented by this design.', '',
        'Persist assignment/exposure/results durably. Resume only not-yet-exposed units under identical provenance;',
        'retain completed successes and failures. A lost in-flight result is unresolved/unknown cost, not silently retried.', '',
        '## Stopping and decision rules—not applied now', '',
        'Fixed horizon4,000; no favorable-p-value stopping, allocation changes, post-result prompt/model/threshold',
        'changes or failure replacement. Inspect health/error counts for predefined operational safety only.',
        'Abort on provenance/assignment mismatch, duplicate primary units, service outage>300s, operational',
        'errors>5% after100 applicable completions, sustained<512MiB RAM, disk<2GiB or unrecoverable logs.',
        'An aborted experiment is incomplete, not a statistically valid completed experiment.', '',
        '**Ship B:** valid completed approved experiment, overall p<.05 and positive95% CI, gain≥5pp, all global',
        'guardrails pass with complete telemetry, and proposed cost ceilings pass. Significance alone is insufficient.',
        '**Selective deployment:** consider a subtype only with primary gating, corrected subtype and interaction',
        'evidence, positive simultaneous CI, ≥5pp gain and its resource/cost limits. A real-world type classifier',
        'must be validated; ground-truth labels cannot route serving traffic. Ungated findings support follow-up only.',
        '**Keep A:** no established meaningful improvement or unacceptable resources; an inconclusive/invalid',
        'experiment retains A operationally pending evidence. Failure to prove superiority is not equivalence.',
        'No current deployment choice is made.', '',
        '## Runtime and storage feasibility estimates', '',
        f"Expected {runtime['independent_inference_requests']:,} requests; ~{runtime['expected_model_calls']:.1f} model calls and "
        f"{runtime['expected_search_calls']:.1f} search calls (expectations can be fractional).",
        f"Mean-based sequential runtime estimate: {runtime['pilot_mean_projection_hours']:.3f} hours; "
        f"{runtime['expected_sequential_requests_per_second']:.3f} requests/s. Illustrative1.5× load scenario: "
        f"{runtime['stress_scenario_hours']:.3f} hours, not a confidence bound.",
        f"Projected observed-token lower bound: {runtime['observed_token_projection_lower_bound']:,.0f}; unknown B failed-call tokens are not invented.",
        f"Original-response cache serialization estimate: {runtime['serialized_cache_payload_estimate_bytes']/2**20:.2f}MiB; "
        f"with an assumed2× storage overhead, {runtime['cache_storage_with_assumed_overhead_bytes']/2**20:.2f}MiB.",
        'Cache size comes from pilot original-response JSON byte lengths, not implemented cache entries; it excludes',
        'trajectory blobs, compression and exact database/filesystem overhead. Benchmark future storage separately.',
        'The pilot used the CPU encoder (eight threads), local Ollama GPU inference and ~16GB host RAM; recorded',
        'RTX3060 Laptop VRAM is6GB. Low free RAM/background load caused substantial timing variability. Reuse',
        'the same context settings and warmup policy; avoid concurrent A/B inference that changes resource contention.', '',
        '## Validation and reproducibility', '',
        f"{validation['tests']['tests']} tests passed, zero failures/errors/skips, including existing real Ollama/Qdrant tests",
        'on hand-written questions and new known-example power, feasibility, inverse-MDE, cost-edge, config, capacity',
        'and frozen-pipeline tests. No candidate inference or final significance test was run.', '',
        '```powershell', 'uv run --locked python scripts/power_analysis.py',
        'uv run --locked python scripts/power_sensitivity.py',
        'uv run --locked python scripts/power_analysis.py --check',
        'uv run --locked python scripts/verify_experiment_design.py',
        'uv run --locked python scripts/report_experiment_design.py', '```', '']
    tracking = ROOT / 'reports/phase6_mlflow.json'
    if tracking.exists():
        info = json.loads(tracking.read_bytes())
        out += [f"Design-only MLflow experiment `{info['experiment_name']}`, run `{info['run_id']}`; "
                'tagged proposed, not an executed final experiment. Historical/pilot runs remain untouched.', '']
    out += ['References: [Statsmodels two-proportion power](https://www.statsmodels.org/v0.14.6/generated/statsmodels.stats.proportion.power_proportions_2indep.html),',
        '[NormalIndPower sensitivity](https://www.statsmodels.org/stable/generated/statsmodels.stats.power.NormalIndPower.solve_power.html),',
        '[independent-proportion intervals](https://www.statsmodels.org/stable/generated/statsmodels.stats.proportion.confint_proportions_2indep.html).', '',
        '**Approval needed next:** review the5pp practical target, proposed resource/error limits,4,000-unit fixed horizon',
        'and the analysis/stopping plan. All approval flags remain false. Stop after Phase6; do not start Phase7.', '']
    (ROOT / 'reports/phase6_experiment_design.md').write_text('\n'.join(out), encoding='utf-8', newline='\n')
    print('Wrote proposed Phase6 report and standalone power chart; execution approval remains false.')


if __name__ == '__main__':
    main()
