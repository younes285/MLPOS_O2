# Phase 8: completed randomized RAG experiment, version 2

The new fixed-horizon experiment completed **4000 fresh primary requests**, A2072/B1928,
through the serving API. Each question ran only its sticky assigned variant. All failures
remain in their assigned denominators. Satisfaction is the simulated EM/F1 resolution
proxy, not feedback from real users. These are descriptive results; no outcome
hypothesis tests, final guardrail inference or deployment recommendation were performed.
Work stops after Phase 8.

## Prior abort, approval and runtime amendment

Version 1 stopped after 70 requests under its original RAM-abort rule. All 219 original
evidence files, their hashes, SQLite backup, three KILLED MLflow runs and the independently
verified ZIP archive remain preserved. The initial report is `phase8_v1_aborted.md`.
None of those 70 responses or scores enters version 2's primary analysis.

The user explicitly approved a new 4000-question experiment, including fresh evaluation
of the previously seen 70. Their prior exposure is disclosed: this is a randomized
comparison conditional on the same fixed benchmark, **not a completely untouched holdout**.
No hypotheses, scientific thresholds or pipelines were tuned after the aborted prefix.
The new preregistered identity/salt and unique request/user namespace produced A2072/B1928
on the first assignment; there was no resalting or rebalancing.

A preliminary development-only loaded soak with the default backend cache crossed the
preventive memory floor after 30 non-primary calls; zero v2 primary requests had run.
The user then explicitly approved an identical **512 MiB RAM prompt-cache cap** for A/B.
The installed backend documents an 8192 MiB default. The actual frontend and model worker
were attested to inherit `LLAMA_ARG_CACHE_RAM=512`. Model weights/digest, prompts,
context8192, output256, temperature0, seed42, retrieval and agent limits did not change.
Cache policy affects latency/compute reuse: pilot/version-1 timing is not directly
comparable solely as a RAG-variant effect. Both version-2 arms shared the capped runtime.

The pre-cap manifest/freeze and failed-soak evidence are retained under `amendments/`.
All 4000 question/user/variant rows stayed byte-identical across the runtime amendment.
Only provenance changed before the first primary exposure. A subsequent **56-request
uncached development/handwritten soak passed**, with loaded RAM about4GiB and stable
headroom above the new admission threshold. No candidate was used in these soaks.

## Frozen design and provenance

- Experiment: `o2_rag_ab_v2`; Git base `dad61673d4508436b7c95630687fa8a5305b238f`.
- Active manifest SHA-256: `b080f0e63cf70fa5a78a9b531f781a7d6135e70e2abde72207281f7de875d4e1`.
- Original scientific YAML SHA-256: `6f7520f815b6df0f67211f265883416e9981b27ef1a69c9956df2c8b20307a2b`.
- Pipeline fingerprint: `457b5abd1355542e5f61f8fb7039d6b6ea2c561bd2906f4b479f519e213248b9`.
- Model digest: `357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b`.
- Dataset fingerprint: `5fcc49d07a213596f311580941b2ade0889c1af7ac9e641be2ec695bad9f3843`.
- Full candidate census, ID-sort then seed42 shuffle, 3196 bridge/804 comparison.
- One unique simulated user/request/question per primary unit; no pilot/development overlap.
- Approved 50/50 sticky SHA-256 assignment, unchanged original hashing specification.
- Resolution `EM == 1 or F1 >= 0.8`, sample4000, alpha.05, power.8, practical gain5pp.
- All original model/prompt/retrieval/scoring/agent budget source fingerprints unchanged.
- Guardrails unchanged: Bp95<=5000ms and B/A<=2; mean tokens<=3000 and B/A<=2;
  operational error<=1% and B-A<=1pp; original statistical tests/multiplicity unchanged.

## Overall descriptive results

| Group | Assigned/completed | Resolved | Resolution | EM | Mean F1 | Mean ms | Median ms | p95 ms | Observed tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 4000 | 1654 | 0.413 | 0.376 | 0.482 | 1661.33 | 1339.83 | 3237.02 | 11,372,721 |
| A | 2072 | 864 | 0.417 | 0.378 | 0.484 | 1098.12 | 1077.05 | 1409.70 | 2,900,196 |
| B | 1928 | 790 | 0.410 | 0.373 | 0.481 | 2266.60 | 2111.15 | 3624.62 | 8,472,525 |

## Bridge

| Group | Assigned/completed | Resolved | Resolution | EM | Mean F1 | Mean ms | Median ms | p95 ms | Observed tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 3196 | 1219 | 0.381 | 0.341 | 0.455 | 1683.55 | 1353.27 | 3264.58 | 9,238,161 |
| A | 1646 | 645 | 0.392 | 0.349 | 0.463 | 1125.26 | 1102.41 | 1428.21 | 2,349,370 |
| B | 1550 | 574 | 0.370 | 0.334 | 0.446 | 2276.41 | 2117.60 | 3635.06 | 6,888,791 |

## Comparison

| Group | Assigned/completed | Resolved | Resolution | EM | Mean F1 | Mean ms | Median ms | p95 ms | Observed tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 804 | 435 | 0.541 | 0.512 | 0.592 | 1573.00 | 1197.77 | 3052.50 | 2,134,560 |
| A | 426 | 219 | 0.514 | 0.493 | 0.565 | 993.26 | 979.34 | 1218.47 | 550,826 |
| B | 378 | 216 | 0.571 | 0.534 | 0.622 | 2226.36 | 2098.35 | 3467.94 | 1,583,734 |

Complete actual token telemetry: 4000/4000.
Observed total tokens are a lower bound: False.
Missing/partial telemetry is never fabricated as zero; conservative agent charges are
not relabeled actual consumption. `summary.json` retains input/output tokens, calls,
refusal/error/invalid rates, terminations, budgets and efficiency by variant/type.
`phase8_v2_failures.json` lists every refusal/non-answer, partial-token and budget record.

## Runtime, resource pauses and safe resume

Primary first-assignment to last-completion wall time: **7644.06s (2.123h)**.
Sum of original inference time: 6645.31s. Session
elapsed time is 7705.45s; recorded resource/service
waiting totals 61.05s, including the initial stability gate.
Pre-dispatch waits and replay are separate from original request latency; full wall time
is retained. The minimum sampled available RAM was
2.220GiB across 7630
one-second samples; telemetry gaps: 0.

The outcome-blind resource controller stops dispatch below1.5GiB for5s and requires
3GiB for60s before resuming. The unchanged critical512MiB/60s and disk2GiB conditions
become recoverable pauses when integrity is intact. Active request deadlines and B's
3-search/4-model/20k-token limits are never extended. Integrity failures and the existing
operational-error stop remain terminal. Pause caps are24h per incident/72h cumulative.

Every terminal response and checkpoint is written atomically after its durable SQLite
completion. A single-owner lease prevents duplicate runners. Resume reconciles exact
source/config/model/dataset/manifest identities, skips completed requests and recovers
durable completions without model retries. An ambiguous lost exposure is unresolved
with unknown cost and cannot be silently repeated. Progress was logged every100
completions with ETA, throughput, operational failures, cache and available resources.
Execution never inspected EM/F1 or favorable resolution comparisons.

## Separate cache replay

After primary completion,100 repeated users/questions with new replay request IDs
retained their assigned variant and exact immutable original result. New tokens,
retrieval calls and model calls were all **zero**. Replay took8.297s,
throughput12.05requests/s; mean/p95 serving latency
4.471/5.404ms.
These100 events are excluded from the4000-question sample and original inference metrics.

## Integrity, tests and versioning

The independent audit verified4000 result/cache checksums, exactly one uncached primary
exposure per unit, unchanged assignments/scientific files/data/embeddings, complete
failure accounting and no old results or replay in the new primary sample. The final
preplanned SRM integrity audit: chi-square5.184000,
p=0.022796 against alpha.001; anomaly=False.
This is allocation integrity, not an outcome superiority test. No final resolution,
Welch, subgroup significance test or deployment decision was performed.

**208 full tests passed**, zero failures/errors/skips, including real
Ollama/Qdrant and resource pause, telemetry-gap, resume/no-repeat, scientific-config,
manifest, evaluation and bounded-memory credential-scanner regressions.

The first host-context post-run test attempt failed before publication:43 fixture setup
errors could not access the shared host temporary directory, and one Git fixture could
not read the approved commit in that context. Its original XML and finalizer error log
are preserved under `test_attempts/host_temp_and_git_trust_failure.xml` and
`test_attempts/finalizer_failure.stderr.log`. Revalidation uses a fresh workspace-local
temporary directory and process-scoped Git safe.directory for this exact repository.
No global permissions/configuration or experimental outcomes were changed; no primary
inference was repeated to resolve these test-environment failures.

`O2_RAG_Final_AB_v2` is a separate MLflow experiment; exact run IDs/readback evidence are
in `reports/phase8_v2_mlflow.json`. Previous experiments, including aborted version1,
remain unchanged. Full predictions, trajectories, manifests, resource/progress logs,
SQLite and MLflow snapshots are tracked by `artifacts/phase8_v2.dvc`; the original
`artifacts/phase8.dvc` preserves the abort. Credential review and actual DagsHub/GitHub
publication status are recorded in the corresponding payload/versioning reports.

## Reproduce saved evidence

```powershell
$env:PYTHONPATH = 'src'
uv run --locked dvc pull artifacts/phase8.dvc artifacts/phase8_v2.dvc --remote dagshub
uv run --locked python scripts/verify_v2.py --snapshot
uv run --locked python scripts/report_v2.py
```

Do not regenerate either manifest or rerun completed primary inference. A completed
version2 refuses new primary traffic. Restoring an interrupted version2 requires the
exact source/configuration freeze, the capped/attested backend and serving API, the
intact ledger, and successful resource gates. MLflow snapshots retain original artifact
URIs; use the earlier documented relocation/relogging procedure on a different path.
