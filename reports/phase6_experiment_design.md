# Phase 6: Proposed O2 A/B experiment design and power analysis

**Status: design complete for review; not approved for execution.** Phase7 requires explicit user approval
of this design and its guardrails. No final sampling, assignment, router, cache, traffic, candidate inference,
final significance test or deployment decision was implemented or executed.

## Verified baseline and pilot inputs

Phase5 is complete and published at `c20494c414dc94479a23538efd4cc76d940f55c6`.
Recomputed all 300 saved pilot responses and checked MLflow run metrics,
frozen sources, data/vector fingerprints and 104 historical artifact hashes.
Adding Statsmodels0.14.6 and Patsy changes the design environment/lock only. The six inference library versions,
both models/configurations, prompts, scorer and shared hybrid K=8 retriever remain unchanged. The historical
Phase5 lock hash remains in its immutable freeze/Git history; it is not rewritten to pretend design dependencies
were present during pilot inference.

Frozen pipeline version `457b5abd1355542e5f61f8fb7039d6b6ea2c561bd2906f4b479f519e213248b9`; dataset `5fcc49d07a213596f311580941b2ade0889c1af7ac9e641be2ec695bad9f3843`.
Model `qwen2.5:3b-instruct-q4_K_M`, digest `357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b`.

| Pilot metric | A | B |
| --- | ---: | ---: |
| Questions per variant | 150 | 150 |
| Resolved | 57 / 150 | 61 / 150 |
| Resolution | 38.0000% | 40.6667% |
| p95 end-to-end latency | 2572.64 ms | 7045.87 ms |
| Observed tokens/question | 1441.30 | ≥4311.10 |
| Operational errors | 0.0000% | 0.6667% |

The pilot is paired (both pipelines answer each of150 questions). Its observed difference is
**2.6667 percentage points**, uncertain rather than an established effect.
One B HTTP500 response has partial tokens; observed B token sums/ratios are lower bounds, not zero-filled
complete costs. Invalid output and that service error both remain unresolved in the pilot denominator.
The marginal Wilson95% interval for the pilot A rate is 0.3062–0.4598; this is not a test or independent-arm CI of the paired pilot difference.

## Experiment definition and primary endpoint

`o2_rag_ab_v1`: A=Classic RAG, B=Agentic RAG, allocation50/50. Randomize on `user_id`; one unique
simulated user receives one unique question in exactly one variant. The primary denominator is all eligible
assigned questions. Resolution stays `EM == 1 or F1 >= 0.8`; refusals, invalid output, timeouts, operational
failures and explicitly lost results are unresolved. No outcome-dependent exclusions or failure replacement.

H0: pB=pA; H1: pB≠pA. Future primary test: two-sided pooled two-proportion z-test, α=.05,
95% Newcombe risk-difference CI, target power80%. Report percentage-point and relative improvement,
p-value, group sizes and Cohen h. A statistically significant negative effect cannot recommend B.
**Proposed practical minimum: +5 percentage points**, five additional resolutions per100 questions to justify
the agent’s substantial resource overhead. This is a stakeholder policy proposal requiring approval, not a
threshold estimated to match the observed +2.67-point gain. Practical and statistical significance are separate.

## Reproducible power analysis

Main method: Statsmodels `power_proportions_2indep`, pooled null and unpooled alternative variances,
both normal rejection tails. Solve continuously, round up and verify integer minimality. Equal-arm cross-check:

```text
pB = pA + delta; pbar = (pA+pB)/2
n_per_arm ≈ [z_(1-alpha/2)*sqrt(2*pbar*(1-pbar))
            + z_power*sqrt(pA*(1-pA)+pB*(1-pB))]^2 / delta^2
```

The closed formula approximates the positive alternative by omitting the tiny opposite tail. A separate
Cohen-h/NormalIndPower arcsine calculation is retained as a different approximation, not used to cherry-pick
a smaller sample. Planning assumes independent Bernoulli units and normal approximation, not exact finite-sample power.

| Improvement | A baseline | Expected B | Target power | Per variant | Total | Feasible ≤4,000? | Power at4,000 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 2.0000 pp | 38.00% | 40.0000% | 80% | 9,336 | 18,672 | no | 25.409200% |
| 3.0000 pp | 38.00% | 41.0000% | 80% | 4,168 | 8,336 | no | 49.233538% |
| 4.0000 pp | 38.00% | 42.0000% | 80% | 2,354 | 4,708 | no | 73.321060% |
| 5.0000 pp | 38.00% | 43.0000% | 80% | 1,512 | 3,024 | yes | 89.663806% |
| 8.0000 pp | 38.00% | 46.0000% | 80% | 597 | 1,194 | yes | 99.925381% |
| 10.0000 pp | 38.00% | 48.0000% | 80% | 384 | 768 | yes | 99.999571% |
| 2.6667 pp | 38.00% | 40.6667% | 80% | 5,267 | 10,534 | no | 40.769769% |

![Power versus effect at the available capacity](phase6_power_curve.png)

With4,000 independent units (~2,000 each), the80% MDE is **4.3420 pp**; the90% MDE is 5.0296 pp. Power for the observed pilot difference is only **40.77%**.
The2,3,4-point scenarios all exceed capacity at80% power. Do not manufacture more observations by
repeating cached questions, assigning duplicate users, counting both pilot responses as independent, or
treating the final design as4,000 observations per arm.

## Recommended horizon, allocation variation and sensitivity

**Recommend all4,000 available candidates**, one exposure each, without replacement. This is4,000 total
inference requests, not8,000. At the proposed5-point effect, balanced power is
89.6638%, above80% but slightly below90%. It does not solve the underpowered pilot-sized gain.
Failures stay in the denominator, so there is no post-hoc sample-size inflation or replacement to compensate for errors.

Independent50/50 hash assignments have a99% binomial planning interval of 1919–2081 users in either arm (actual coverage 99.0050%).
At its two endpoints the worst5-point power is 89.6112%; worst80% MDE 4.3462 pp. Use actual counts later; never rehash to obtain balance.

| Baseline sensitivity | Total needed for5pp/80% | Power at4,000/5pp | MDE at4,000/80% |
| ---: | ---: | ---: | ---: |
| 30.6237% | 2,780 | 91.9458% | 4.1549 pp |
| 38.0000% | 3,024 | 89.6638% | 4.3420 pp |
| 45.9756% | 3,136 | 88.5955% | 4.4255 pp |

| Improvement | Per variant for90% | Total for90% | Feasible? |
| ---: | ---: | ---: | --- |
| 2.0000 pp | 12,497 | 24,994 | no |
| 3.0000 pp | 5,578 | 11,156 | no |
| 4.0000 pp | 3,151 | 6,302 | no |
| 5.0000 pp | 2,024 | 4,048 | no |
| 8.0000 pp | 798 | 1,596 | yes |
| 10.0000 pp | 513 | 1,026 | yes |
| 2.6667 pp | 7,050 | 14,100 | no |

The4,000 count is the maximum from the existing dataset manifest. Unique IDs prevent repeated-unit
pseudo-replication but cannot prove semantic independence across related Wikipedia topics/documents.
Before future assignment, audit duplicate IDs and duplicate canonical question text; if true independent
capacity is smaller, amend/reapprove sample size and power before exposure rather than silently claiming4,000.

## Sampling and sticky-assignment specification, not execution

Use the full3,196 bridge/804 comparison candidate population, seed42, a stable-ID starting order and a
seeded permutation. Generate one future unique user per shuffled question, independently of ground truth
and expected variant correctness. No question IDs were sampled or user IDs generated in this phase.
Hash UTF-8 `experiment_id|assignment_salt|user_id` with SHA-256; interpret its first8 bytes as unsigned
big-endian, A below2^63 and B otherwise. Freeze salt `o2_rag_ab_v1_seed42`; do not vary it after seeing
balance or outcomes. Future code must verify repeat users keep their original assignment. Type labels
may audit sampling/analysis but must not influence the hash or serve as a real-world routing oracle.

## Proposed resource guardrails—not approved

| Metric for B | Absolute limit | Relative limit | Pilot point context only |
| --- | --- | --- | --- |
| p95 latency | ≤5,000ms | B/A≤2 | B=7045.87ms; ratio=2.739 |
| Mean total tokens/assigned question | ≤3,000 | B/A≤2 | B≥4311.10; ratio≥2.991 |
| Operational error rate | ≤1% | B−A≤1pp | B=0.6667%; A=0.0000% |

Rationale: a proposed interactive5-second tail budget, no more than doubling control resource use, and
a3,000-token average ceiling. These are transparent policy choices pending stakeholder approval. Pilot
B’s latency and observed lower-bound token point values exceed them; they were not relaxed to force B to pass.
The pilot is not a formal final guardrail test, and its partial token telemetry cannot establish a pass.

For final complete data, bootstrap independent units within each arm (and arm/type for subgroups),20,000
replicates, seed42. Evaluate B’s absolute quantities and B/A ratios directly. Use Clopper-Pearson for B
operational-error rate and Newcombe for its B−A difference. Apply Bonferroni across18 conditions
(six each overall/bridge/comparison): marginal two-sided confidence1−.05/18; bootstrap tails.05/36 and
1−.05/36. Family confidence is nominal95%; bootstrap tail coverage remains approximate.

**Pass:** all relevant upper bounds satisfy approved limits and telemetry/integrity are complete.
**Fail:** any relevant lower bound exceeds its limit. **Inconclusive:** a bound crosses a limit, required
telemetry/ratio denominator is missing, or integrity/approval fails. Inconclusive cannot authorize shipping.
Retain actual returned timeout/error latencies; absent terminal times remain unknown/censored, not fast
successes. Do not drop errors, fill unknown tokens with zero or use complete cases to establish a pass.

## Future statistical analysis and integrity plan

The machine-readable `phase6_statistical_analysis_plan.json` specifies all tests and edge cases.
Two-sided Welch tests compare **mean** latency and tokens, with mean-difference CIs and Holm correction
within those two secondary exploratory tests. Welch does not testp95 and is not the tail guardrail.
The final SRM audit uses chi-square against50/50, df1, α=.001. Audit unique user/question IDs, duplicate
and missing exposures, sticky assignment, exact manifest/result linkage, configuration fingerprints and
split non-overlap. An SRM or provenance failure invalidates interpretation; never delete rows to fix it.

Predefine bridge and comparison analyses. Report sample sizes, rates, risk differences, ordinary95%
descriptive CIs, resource consumption and adjusted inference. Primary efficacy is the first-stage test;
only after positive primary rejection test the two subgroup effects plus a risk-difference interaction
using Holm at family.05. Interaction is (RDcomparison−RDbridge), with four-cell binomial variance.
Also report Bonferroni98.3333% simultaneous subgroup/interaction CIs for confirmatory decisions.
Without passing the primary gate, subtype results remain exploratory and need a new confirmatory study.
One significant subgroup and one nonsignificant subgroup do not by themselves establish heterogeneity.

## Cost, caching and checkpoint protocol

`cost_per_resolution = total_original_inference_cost / resolved_questions`. Use measured total tokens
and execution seconds as separate computational proxies. Include failed-request work. Zero resolutions
make ratios undefined, not zero. Incremental tokens=(tokensB−tokensA)/(resolvedB−resolvedA) only for a
positive denominator. Partial tokens imply lower bounds; no API prices or electricity costs are invented.
Proposed B/A tokens-per-resolution and time-per-resolution ceilings are both2, in addition to guardrails.

Future cache keys include variant, question ID, pipeline fingerprint, model digest and dataset fingerprint.
Keep original answer/citations/status, actual token completeness, uncached/retrieval/generation latency
and provenance immutable. Store replay latency and actual replay computation separately; a replay with
no model call uses no new model tokens but still has lookup overhead. Replays never become independent
primary observations or overwrite original failures. Preserve a failure/tombstone instead of silently replacing it.
No router, answer cache or traffic simulator is implemented by this design.

Persist assignment/exposure/results durably. Resume only not-yet-exposed units under identical provenance;
retain completed successes and failures. A lost in-flight result is unresolved/unknown cost, not silently retried.

## Stopping and decision rules—not applied now

Fixed horizon4,000; no favorable-p-value stopping, allocation changes, post-result prompt/model/threshold
changes or failure replacement. Inspect health/error counts for predefined operational safety only.
Abort on provenance/assignment mismatch, duplicate primary units, service outage>300s, operational
errors>5% after100 applicable completions, sustained<512MiB RAM, disk<2GiB or unrecoverable logs.
An aborted experiment is incomplete, not a statistically valid completed experiment.

**Ship B:** valid completed approved experiment, overall p<.05 and positive95% CI, gain≥5pp, all global
guardrails pass with complete telemetry, and proposed cost ceilings pass. Significance alone is insufficient.
**Selective deployment:** consider a subtype only with primary gating, corrected subtype and interaction
evidence, positive simultaneous CI, ≥5pp gain and its resource/cost limits. A real-world type classifier
must be validated; ground-truth labels cannot route serving traffic. Ungated findings support follow-up only.
**Keep A:** no established meaningful improvement or unacceptable resources; an inconclusive/invalid
experiment retains A operationally pending evidence. Failure to prove superiority is not equivalence.
No current deployment choice is made.

## Runtime and storage feasibility estimates

Expected 4,000 requests; ~8573.3 model calls and 5146.7 search calls (expectations can be fractional).
Mean-based sequential runtime estimate: 2.488 hours; 0.447 requests/s. Illustrative1.5× load scenario: 3.732 hours, not a confidence bound.
Projected observed-token lower bound: 11,504,800; unknown B failed-call tokens are not invented.
Original-response cache serialization estimate: 3.08MiB; with an assumed2× storage overhead, 6.17MiB.
Cache size comes from pilot original-response JSON byte lengths, not implemented cache entries; it excludes
trajectory blobs, compression and exact database/filesystem overhead. Benchmark future storage separately.
The pilot used the CPU encoder (eight threads), local Ollama GPU inference and ~16GB host RAM; recorded
RTX3060 Laptop VRAM is6GB. Low free RAM/background load caused substantial timing variability. Reuse
the same context settings and warmup policy; avoid concurrent A/B inference that changes resource contention.

## Validation and reproducibility

162 tests passed, zero failures/errors/skips, including existing real Ollama/Qdrant tests
on hand-written questions and new known-example power, feasibility, inverse-MDE, cost-edge, config, capacity
and frozen-pipeline tests. No candidate inference or final significance test was run.

```powershell
uv run --locked python scripts/power_analysis.py
uv run --locked python scripts/power_sensitivity.py
uv run --locked python scripts/power_analysis.py --check
uv run --locked python scripts/verify_experiment_design.py
uv run --locked python scripts/report_experiment_design.py
```

Design-only MLflow experiment `O2_RAG_Experiment_Design`, run `b674b89883f74b6f9efb92fb823885b7`; tagged proposed, not an executed final experiment. Historical/pilot runs remain untouched.

References: [Statsmodels two-proportion power](https://www.statsmodels.org/v0.14.6/generated/statsmodels.stats.proportion.power_proportions_2indep.html),
[NormalIndPower sensitivity](https://www.statsmodels.org/stable/generated/statsmodels.stats.power.NormalIndPower.solve_power.html),
[independent-proportion intervals](https://www.statsmodels.org/stable/generated/statsmodels.stats.proportion.confint_proportions_2indep.html).

**Approval needed next:** review the5pp practical target, proposed resource/error limits,4,000-unit fixed horizon
and the analysis/stopping plan. All approval flags remain false. Stop after Phase6; do not start Phase7.
