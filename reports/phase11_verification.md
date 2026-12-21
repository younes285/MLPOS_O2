# Phase 11 verification: CI/CD, reproducibility and reliability

Date: 2026-12-21. Base commit `a270ab1`. No experiment rerun, model download, DVC upload,
dataset/embedding change or change to historical evidence. The experiment stays
descriptive-only (original resource abort); no outcome significance test was run.

## Audit findings

| Area | Before Phase 11 | Action |
| --- | --- | --- |
| GitHub Actions | None | Added `.github/workflows/ci.yml` (4 jobs) |
| Fresh-clone reproducibility | **Broken**: 3 hash-frozen files were hashed as CRLF working copies; any fresh clone (Linux CI included) produced LF bytes and failed frozen-pipeline checks | `.gitattributes` checks those 3 files out with CRLF on every OS. Git blobs and recorded hashes are unchanged |
| Data-dependent tests | 4 tests failed without DVC data | Explicit `requires_data` marker (`tests/conftest.py`); deselected in CI, run locally |
| Lint | No configuration; 122 style findings, mostly in hash-frozen sources | `ruff.toml` enforces correctness rules only (E9, F63, F7, F82) |
| Secret scanning | Project script for changed files only | gitleaks over full history; 242 default-rule hits were all `run_key` SHA-256 values or `tokenizer_revision` commit SHAs, allowlisted by field and hex pattern only |
| `.gitignore` | MLflow default store `mlruns/` not ignored | Added `/mlruns/` |
| README | Stale publication status; final API runtime (`serve_v2.py`, port 8001) undocumented | Corrected and added a Phase 11 operations section |
| Docker | Compose covers Qdrant, Prometheus and Grafana with digest-pinned images; API and Ollama run on the host by design | Kept as is. No custom images exist, so there is nothing to build or publish |

`pyproject.toml` and `uv.lock` are recorded in frozen provenance and were not changed.
Linters run with `uvx` at a pinned version instead.

## Results

| Check | Result |
| --- | --- |
| Full local suite, real integrations (`O2_INTEGRATION=1`, Qdrant + Ollama) | **214 passed**, 0 failed, 0 skipped (92 s); [JUnit](phase11_tests.xml) |
| CI-equivalent run in a clean clone without DVC data | **202 passed**, 0 failed, 8 skipped (7 real-integration, 1 restored-data), 4 deselected (`requires_data`) |
| `uv lock --check` / ruff (correctness rules) / actionlint 1.7 | pass / pass / pass |
| `docker compose config` (both files) | valid; refuses to start without `O2_GRAFANA_ADMIN_PASSWORD` |
| `promtool check config` / dashboard JSON | valid / valid |
| gitleaks v8.21.2, full history (12 commits) with allowlist | no leaks |
| Historical artifact hashes | 6,528 / 6,528 match |
| Frozen execution, shared-closure, pipeline sources | 9 / 27 / 14 unchanged |
| Approved design and statistical analysis plan | unchanged |
| Dataset and embedding fingerprints | match (`5fcc49d0...`; pilot, development, corpus, raw, chunks, embeddings, manifest) |
| Ollama model digest | `357c53fb659c...` matches frozen digest |
| Local `dvc status` | clean (cloud sync verified before Phase 8 publication) |

Machine-readable integrity results: [phase11_verification.json](phase11_verification.json)
(`scripts/verify_phase11.py`, read-only).

## Container and service smoke test (live stack)

Qdrant `/readyz` 200, collection status green with 39,449 points on volume `qdrant_storage`;
Prometheus ready; Grafana database ok; exporter ok; Ollama 0.40.25 reachable. All published
ports bind to 127.0.0.1. The API was intentionally stopped.

## Monitoring

Prometheus target `o2` is `up`. Every `o2_historical_*` series carries `variant` A/B and
`population` labels. Values match the experiment: requests 2,072/1,928, resolution
0.417/0.410, p95 latency 1,410/3,625 ms, mean tokens 1,400/4,394, operational error rate
0/0. The error rate counts every status other than answered/refused/invalid, so timeouts
and dependency errors are included. All 7 Grafana panels return data, and the datasource
health is OK. Historical metrics are labelled frozen and are separate from
`o2_live_service_up`. No cache or inference series exist, so replay cannot appear as new inference.

## Reliability coverage (existing tests, verified passing)

| Requirement | Tests |
| --- | --- |
| Health/readiness, dependency down → 503 | `test_serving::test_api_contract_and_ground_truth_isolation`, `test_unavailable_readiness` |
| Invalid requests → 422 (blank, wrong type, ground-truth fields) | `test_api_contract_and_ground_truth_isolation` |
| A/B routing and sticky assignment | `test_assignment_exact_and_distribution`, `test_recovery_v2::test_new_namespace_stable_assignment_and_no_ground_truth` |
| Timeouts and late results | `test_deadline_late_worker_cannot_modify_state`, `test_agentic::test_total_timeout_and_call_timeout_cap` |
| Dependency failures (mocked) | `test_classic::test_llm_failures_are_not_retried`, `test_retrieval_failures_skip_generation`, `test_agentic::test_retrieval_failures_count_and_can_recover`, `test_malformed_backend_is_durable_failure` |
| Agent step and token budgets | `test_search_and_llm_limits`, `test_token_budget_reserves_the_final_answer_then_stops` |
| Persistent cache replay | `test_cache_original_metrics_duplicate_and_restart`, `test_interrupted_request_never_reexecuted`, `test_corrupt_cache_rejected` |

No new reliability tests were needed.

## Limitations

- Remote CI was verified after publication: run 50700332405 on `0c997f2` passed all 4 jobs.
- The Linux CI install resolves CUDA torch wheels from the frozen lock (multi-GB download).
- Style lint is not enforced, to avoid editing hash-frozen sources.
- Real Ollama/Qdrant integration tests run only locally.
