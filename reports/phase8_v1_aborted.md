# Phase 8: protocol-aborted final experiment

**Phase 8 is incomplete.** The planned 4000-question final experiment stopped after
**70 completed requests**, with **3930 questions unexposed.
The frozen RAM safeguard triggered: available RAM stayed below 512 MiB for at least
60 seconds. The terminal sample was 421.37 MiB.
The run is **aborted and invalid for final confirmatory inference**. It must not be
reported as a completed or statistically valid 4000-question experiment.

## Protocol and preflight

The user approved Phase 7 and authorized Phase 8 under the unchanged Phase 6 design.
The pre-exposure Git commit was `dad61673d4508436b7c95630687fa8a5305b238f`. The manifest hash is
`f0d104213912ec397f91339ee931c14bc55263a5de0bca34eef163b938177554`. All 4000 unique candidate questions were frozen using an
ID-sort then seed42 shuffle, one unique synthetic user/request per question, without
replacement. The planned corpus types remain 3196 bridge and 804 comparison; no pilot
or development question is included. Sticky hash assignment planned A1948/B2052;
these counts were not rebalanced. Only each question's assigned variant was executed.

The shared model digest, 14 pipeline sources, inference dependencies, retrieval,
prompts, corpus/embedding fingerprints, scoring thresholds, agent limits and full
Phase 6 YAML fingerprint matched the approved freeze. No pipeline/configuration was
changed. Ollama and Qdrant were healthy, all prior DVC targets were synchronized, and
the live serving API passed six handwritten original smoke calls plus two zero-compute
cache replays. Ground truth and question-type labels remained outside inference.

After model load, preflight showed approximately 2.53 GB available RAM, 29.0 GB free
disk and 2447/6144 MiB GPU usage. The pilot-based runtime estimate was approximately
2.51 hours for the actual planned allocation. Availability at preflight did not ensure
enough RAM remained available during sustained inference.

## Operational stop and preservation

The resource stop occurred at `2026-12-20T14:38:59.676200+00:00`, 119.24s
after the first primary assignment. Its disk sample remained
26.94 GiB; RAM triggered the stop.
The runner applies the exact preapproved 512 MiB/60s threshold. The first periodic
100-question checkpoint was not reached, so preflight and terminal RAM samples are
saved; no complete per-request RAM time series is claimed.

All 70 assignment/result records are durable in SQLite, with matching
response files, checksums and immutable cache entries. There are zero repeated primary
exposures, primary cache hits, missing completed results or lost in-flight requests.
The checkpoint explicitly records `aborted_do_not_resume` and all remaining unexposed IDs.
Agent trajectories and failures/refusals are preserved. No existing datasets, embeddings,
cache artifacts, historical evaluation results or prior MLflow runs were regenerated.

The frozen SAP `stopping.aborted_experiment` requires an abort to be reported as
incomplete/invalid. Resource recovery does not silently reverse this protocol event.
No primary traffic was restarted and no completed request was repeated. The later
resource recheck after the user closed applications is preserved as an operational event.
Any later continuation needs explicit scope and cannot erase this abort or be claimed
to have satisfied the original stopping protocol.

## Observed results: incomplete exposed prefix only

These denominators contain only the 70 exposed requests, A26
and B44. They are not final 4000-question estimates.
The remaining 3930 questions have no generated outcomes. Satisfaction
is simulated using `EM == 1 or F1 >= 0.8`, not feedback from real users.

| Group | Exposed/completed | Resolved | EM | Mean F1 | Mean latency ms | p95 ms | Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 70 | 28 | 0.3857 | 0.4819 | 1640.63 | 2818.86 | 220,836 |
| A | 26 | 12 | 0.4615 | 0.5661 | 1098.80 | 1412.70 | 36,548 |
| B | 44 | 16 | 0.3409 | 0.4321 | 1960.80 | 3214.39 | 184,288 |

### Bridge exposed prefix

| Group | Exposed/completed | Resolved | EM | Mean F1 | Mean latency ms | p95 ms | Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 54 | 19 | 0.3333 | 0.4422 | 1701.27 | 3032.88 | 176,838 |
| A | 20 | 8 | 0.4000 | 0.5360 | 1120.10 | 1442.99 | 27,844 |
| B | 34 | 11 | 0.2941 | 0.3871 | 2043.13 | 3324.46 | 148,994 |

### Comparison exposed prefix

| Group | Exposed/completed | Resolved | EM | Mean F1 | Mean latency ms | p95 ms | Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 16 | 9 | 0.5625 | 0.6156 | 1435.97 | 2232.09 | 43,998 |
| A | 6 | 4 | 0.6667 | 0.6667 | 1027.81 | 1144.65 | 8,704 |
| B | 10 | 5 | 0.5000 | 0.5850 | 1680.87 | 2288.37 | 35,294 |

There were two refusals, no model/retrieval operational errors, no invalid outputs,
no request timeouts and no agent budget violations in the observed prefix. Complete
actual token telemetry is available for all 70 observations; total
consumption was 220,836 tokens. Original call counts,
latency distributions, termination reasons and descriptive efficiency metrics are in
`summary.json`; per-request scores and trajectories are in the DVC artifact. No
favorable-outcome stopping, configuration tuning, allocation changes or significance
peeking was used.

## Validation, omitted final work and tracking

**196 tests passed**, with zero failures/errors/skips, including real
Ollama/Qdrant integration and synthetic final sampling, split isolation, provenance,
assignment, no-repeat resume, satisfaction, partial telemetry, aggregation and abort
boundary tests. Independent verification checked all exposed records and all 4000
manifest identities, exact split/hash isolation and 63
historical tracked artifact/config hashes. Previous phase artifacts remain unchanged.

The final SRM audit and outcome significance tests were not performed: the completed
final experiment was not reached. The separate primary cache-replay workload was also
not performed. The two preflight smoke replays are non-primary and excluded.

The separate `O2_RAG_Final_AB` MLflow experiment records the exposed prefix with
`execution_status=aborted`, `valid_final_experiment=false`, and **KILLED** runs. Prior
experiments are preserved. Exact run IDs/readback proof are in `phase8_mlflow.json`.
The DVC snapshot retains the frozen manifest, separate evaluation metadata, 70 raw
responses/scores, trajectories, SQLite backup, stop/recovery evidence, test XML and
MLflow backup. Credential review and synchronization are recorded separately; neither
publication nor passing tests changes the aborted experiment's status.

No Phase 9 implementation, final statistical hypothesis test, model training or deployment
recommendation was started. The full Phase 8 completion request remains blocked by the
frozen stopping rule, rather than being represented as completed.
