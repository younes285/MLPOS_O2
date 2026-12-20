# Phase 4 implementation and evidence audit

Historical audit before the corrections. For the corrected implementation and its
new measurements, see [phase4_agentic_rag.md](phase4_agentic_rag.md) and
[phase4_validation.json](phase4_validation.json). The pre-correction audit script
is preserved in the DVC history archive; `scripts/verify_phase4.py` verifies current results.

Audited 2026-12-20 against the supplied Phase 4 requirements. Phase 3 publication at
`d79b1e9b769f1d9d5e824f69dce6dc6f81ce0429` is independently confirmed by the user.
Phase 4 remains untracked and **not ready for acceptance or publication**. This audit
preserves its existing controller, configurations, predictions, trajectories and both
development runs. No new benchmark was run and no Variant A implementation was changed.

## DVC repair and synchronization

The failing `dvc status -v` traceback came from the DVC state SQLite database, while
initializing `State.links`. The default site-cache base is
`C:\ProgramData\iterative\dvc\Cache`; this session cannot use that database normally.
This is not evidence of dataset or embedding corruption.

Using the already documented repository-local `.dvc-site-cache` resolved the error.
The fix is persisted as an absolute `core.site_cache_dir` in ignored `.dvc/config.local`.
Existing authentication settings are preserved. No database, dataset, embeddings,
Qdrant collection or cache artifacts were deleted, moved or regenerated.

Verified commands, using Python 3.11 and locked dependencies:

```powershell
$env:UV_CACHE_DIR = Join-Path (Split-Path (Get-Location)) '.uv-cache'
$env:DVC_GLOBAL_CONFIG_DIR = Join-Path (Get-Location) '.dvc-user-config'
$env:DVC_SYSTEM_CONFIG_DIR = Join-Path (Get-Location) '.dvc-system-config'
$env:DVC_NO_ANALYTICS = 'true'
uv run --locked dvc config --local core.site_cache_dir "$((Get-Location).Path)/.dvc-site-cache"
uv run --locked dvc status
uv run --locked dvc status --cloud --remote dagshub
uv run --locked dvc status artifacts/retrieval.dvc --cloud --remote dagshub
```

Local result: `Data and pipelines are up to date.` Both network-enabled cloud checks:
`Cache and remote 'dagshub' are in sync.` The restricted-network attempt initially
reported dataset objects as `new`; the successful network-enabled checks supersede
that unreliable result. No upload was necessary. Cloud checks were read-only.

All five Phase 1 file hashes, the chunk hash, embedding hash and embedding-manifest
hash match their existing records. The corpus still has 39,369 documents and 39,449
vectors. Real Qdrant integration tests verified the populated collection and vectors.
Pilot/candidate files were only hashed for preservation checks, not loaded as questions.

## Existing work verified and retained

| Requirement | Audit result |
| --- | --- |
| Previous-phase gate and shared artifacts | Phase 3 confirmed; original data, vectors, collection and Variant A preserved. |
| Read-only global search tool | Implemented; shared hybrid K=8; query validation, explicit failures, ranking and latency. Tool timeout gap remains. |
| Plain Python agent | Implemented without orchestration framework. Structured `search` / `final_answer`, targeted follow-up queries, evidence-driven decisions. |
| Bounded execution | Search/LLM caps, repeated-query rejection, final-call reserve and termination reasons implemented. Deadline and token enforcement gaps remain below. |
| Evidence/context | Request-local store, document citation IDs, distinct chunks retained, search provenance, deterministic best-rank/search-order selection, excluded evidence recorded. |
| Safety | Strict action allowlist, argument/output validation and citations limited to final visible evidence. Tests reject shell/Python actions even when injected through retrieved text. |
| Trajectory logging | Observable actions, query/results, visible evidence, call latency and cumulative tokens saved. Exported JSONL lacks a final summary record. |
| Shared response/scoring | Shared validator and HotpotQA scoring; aggregate token/call counts include every observed LLM call. Failed requests remain in denominator. |
| Development evaluation | Both runs cover the same 50 development IDs, with all/bridge/comparison slices, outcome, efficiency, coverage and trajectory metrics. |
| Paired A/B comparison | A was rerun beside B; shared model/retriever, alternating AB/BA order, common context constraints and threshold. Saved source hashes match. |
| Resource awareness/resume | Tokens, elapsed time, per-resolved costs and incremental JSONL exist; no invented API costs. Resume identity/evidence gaps remain. |
| Testing | Existing complete suite: 106 passed, zero failures/errors/skips, including real services. Three new strict expected-failure specifications reproduce enforcement defects. |
| Documentation | CLI and report generator exist, but completion report, notes and Phase 4 README instructions are absent. This audit is not the completion report. |
| Publication | Phase 4 remains untracked; no staging, commit or push performed. No new DVC pointer. |

## Recomputed development comparison

`scripts/audit_phase4.py` checks both raw JSONL files (100 unique A/B records each),
question IDs/text/order, recorded source/config/model identity, token sums, visible
citations, execution counts and fingerprints. It recomputes every stored metric and
paired-outcome slice from the original development gold labels using the unchanged
shared scorer. Run 2 predictions and exported trajectory steps exactly match its raw
log. Structured evidence: `reports/phase4_audit.json`.

Both runs use Qwen2.5 3B Q4_K_M, digest
`357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b`, Ollama 0.40.25,
temperature 0, seed 42, context 8192, maximum output 256, evidence budget 4096.
Retrieval uses the pinned BGE encoder on CPU and the LLM is recorded fully in VRAM on
the RTX 3060 Laptop GPU. Neither algorithm sees gold answers or question types.
Resolution remains `EM == 1 or F1 >= 0.8`.

Run 2 is the current exported evaluation, not selected here as the better run:

| Metric | A | B | B minus A |
| --- | ---: | ---: | ---: |
| Exact Match | 34% | 42% | +8 percentage points |
| Mean F1 | 0.480880 | 0.560889 | +0.080009 |
| Resolution | 38% (19/50) | 44% (22/50) | +6 percentage points |
| Refusal | 10% | 0% | -10 percentage points |
| Invalid output / operational error | 0% / 0% | 0% / 0% | 0 |
| Valid citation IDs | 100% | 100% | 0 |
| Supporting-document coverage, accumulated / final context | 89% / 89% | 88% / 88% | -1 / -1 percentage point |
| All supporting documents retrieved | 78% | 76% | -2 percentage points |
| Mean latency | 2.892 s | 4.192 s | +1.300 s |
| Median latency | 1.367 s | 3.109 s | +1.742 s |
| p95 latency | 10.385 s | 11.912 s | +1.527 s |
| Mean input tokens | 1,393.46 | 4,679.94 | +3,286.48 |
| Mean output tokens | 28.40 | 92.24 | +63.84 |
| Mean total tokens | 1,421.86 | 4,772.18 | +3,350.32 |
| Mean retrieval calls | 1 | 1.68 | +0.68 |
| Mean LLM calls | 1 | 3.58 | +2.58 |

Run 2 B uses 3.36 times the tokens and 1.45 times the mean latency. All 84 executed
search calls succeeded. There were 45 rejected repeated-query proposals among 129
search proposals (34.88%); these are also the 45 invalid actions among 179 LLM calls
(25.14%), not additional malformed JSON failures. Search-limit reached: 10%; LLM-call
limit reached: 58%, including answers accepted on the fourth call. All 50 terminated
with a final answer. A limit flag does not mean the request failed.

| Slice | A EM / F1 / resolution | B EM / F1 / resolution |
| --- | --- | --- |
| Bridge (40) | 35% / 0.509433 / 40% | 35% / 0.509444 / 37.5% |
| Comparison (10) | 30% / 0.366667 / 30% | 70% / 0.766667 / 70% |

| Run 2 resource measure | A | B |
| --- | ---: | ---: |
| Total tokens | 71,093 | 238,609 |
| Tokens per resolved question | 3,741.74 | 10,845.86 |
| Sum of request durations | 144.58 s | 209.59 s |
| Request time per resolved question | 7.61 s | 9.53 s |

Run 1 is also retained and independently recomputed:

| Run | A EM / F1 / resolution | B EM / F1 / resolution | A mean / p95 latency | B mean / p95 latency |
| --- | --- | --- | --- | --- |
| 1 | 34% / 0.480880 / 38% | 40% / 0.554222 / 42% | 4.534 / 12.292 s | 3.121 / 7.861 s |
| 2 | 34% / 0.480880 / 38% | 42% / 0.560889 / 44% | 2.892 / 10.385 s | 4.192 / 11.912 s |

The latency ordering reverses between runs. Interleaving reduces systematic order
bias, but does not establish a stable latency advantage. Both metadata records report
zero resumed results. The logs prove alternating execution order, not the warmup
history or stable background resource usage. No recorded rationale for the second
run was found; both must be disclosed. No significance tests or shipping decision.

## Did additional search recover evidence?

Run 2 paired outcomes: both resolve 14, A fails/B resolves 8, A resolves/B fails 5,
both fail 23. A missed required documents on 11 questions; B recovered all documents
on one of these and resolved it, while losing full evidence coverage on two questions
where A had it. B searched more than once on 29 questions. Later searches added a
required document on only four questions, three of which B resolved. These descriptive
counts do not prove that extra searches caused any answer improvement.

The apparent aggregate gain is concentrated in the ten comparison questions; bridge
resolution falls from 16/40 to 15/40. Citation validity proves identifiers were supplied,
not that the text actually supports the answer. B also permits another bounded LLM
action after invalid output, unlike A's single-call baseline; all such work is charged.

## Confirmed blockers and missing evidence

1. **Retrieval/request deadline enforcement.** `SearchTool` directly invokes synchronous
   retrieval without a per-call timeout or remaining request deadline. Its shared
   Qdrant client has a fixed 120-second timeout, but encoding/BM25 and total retrieval
   are not bounded by the request's remaining time. `remaining_time` for LLM calls is
   computed before context construction, and no deadline check follows the final LLM
   response. Tests reproduce a ten-second retrieval under a one-second deadline and
   acceptance of a late final answer. Remaining time and token budget are also absent
   from the model's `REMAINING` text (only search/action counts are present).
2. **Cumulative token enforcement.** The controller plans from an estimate and records
   actual model counts, but does not reject an actual cumulative overrun before
   accepting a final answer. A deterministic test returns an answered response with
   2,020 tokens against a 1,800-token budget. It reserves future-call capacity only
   after evidence exists; the initial search decision can exhaust a tight budget.
   Saved real runs fit their configured limits, so these are robustness defects,
   not evidence that the saved measurements exceeded those limits.
3. **Resume/provenance completeness.** The run key hashes model/runtime, data identity
   and eight sources, but omits the evaluation/scoring implementation, retrieval
   configuration, `uv.lock`, actual embedding hashes and hardware. Hardware or scoring
   changes could silently reuse records. Malformed lines anywhere are skipped as
   though they were a truncated tail. Tighten validation before relying on interrupted
   evaluation across sessions; preserve already valid results.
4. **Standalone trajectory export.** JSONL has step actions and raw final JSON, but no
   normalized final answer/citations, termination reason or total call-count summary.
   These exist in predictions and require a join. Add a linked summary or request
   record for complete independently interpretable trajectories, including failures.
5. **Benchmark evidence and documentation.** Smoke/runtime-estimate commands exist,
   but no persisted smoke/estimate record was found for these runs. Hardware metadata
   is a single snapshot; record start/end conditions and explanations for repetitions.
   `reports/phase4_agentic_rag.md` and `reports/phase4_notes.md` are absent. README lacks
   Phase 4 ask/smoke/evaluate/trajectory/comparison commands. The completion report
   generator expects `artifacts/phase4_tests.xml`, which is absent; this audit's 106-test
   record is `artifacts/phase4_audit_tests.xml` and should not be presented as proof
   that the known blockers are fixed.

## Validation and next actions

Executed `uv run --locked pytest -q --junitxml=artifacts/phase4_audit_tests.xml` with
`O2_INTEGRATION=1`: **106 passed**, no skipped/failed/error tests, in 44.13 seconds.
The local-Qdrant payload-index warning is expected in the mocked/local indexing test.
Then ran `uv run --locked pytest -q tests/test_agentic_audit.py -rx`: **three strict
expected failures** reproducing the defects above. They are open requirements, not
passing validation. Real tests confirm services and schema/limits on smoke questions;
they do not establish that all guardrails are implemented correctly.

Reproduce the artifact audit without inference:

```powershell
uv run --locked python scripts/audit_phase4.py
uv run --locked pytest -q tests/test_agentic_audit.py -rx
```

Fix the confirmed B-only guardrails, add passing regression tests and complete
provenance/trajectory/documentation requirements. Preserve both historical runs as
pre-fix evidence. Any changed controller/configuration needs a separately identified,
paired development run after smoke/runtime estimation, without altering A. Complete
the report and validation before reviewing publication. Phase 5 remains out of scope.
