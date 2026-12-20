# Final project analysis and demonstration

The completed 4,000-question dataset is **descriptive evidence only**. Keep Classic
RAG (A) as the operational default; do not promote B on this experiment. This is
neither proof A is superior nor evidence of equivalence. No outcome hypothesis
tests, confidence-bound guardrail tests, synthetic significance demonstration,
or additional experimental requests were performed in Phase 9.

## Architecture and reused work

FastAPI provides sticky SHA-256 assignment and durable SQLite original-response
caching. Both variants use the same pinned Qwen 2.5 3B model, prompts/configuration
versions, global HotpotQA corpus, BGE embeddings, Qdrant and hybrid BM25/RRF K=8.
A retrieves once and generates once; B iterates within frozen tool, token and time
budgets. Original inference and replay delivery costs stay separate. MLflow stores
versioned runs; DVC/DagsHub stores large artifacts; GitHub stores code and reports.
No pipeline, model, retrieval, dataset, experiment or historical artifact changed.

## Final descriptive comparison

| Metric | A: Classic | B: Agentic |
| --- | ---: | ---: |
| Assigned / completed | 2,072 / 2,072 | 1,928 / 1,928 |
| Resolved | 864 (41.70%) | 790 (40.98%) |
| Exact Match | 37.84% | 37.29% |
| Mean F1 | 0.4838 | 0.4805 |
| Mean / p95 latency | 1.098 / 1.410 s | 2.267 / 3.625 s |
| Total tokens | 2,900,196 | 8,472,525 |
| Mean tokens / assigned question | 1,399.71 | 4,394.46 |
| Tokens / resolution | 3,356.71 | 10,724.72 |
| Execution seconds / resolution | 2.633 | 5.532 |
| Retrieval / model calls | 2,072 / 2,072 | 3,112 / 6,491 |
| Operational errors / timeouts | 0 / 0 | 0 / 0 |
| Refusals / invalid outputs | 191 / 3 | 7 / 13 |

B's observed resolution difference is -0.724 percentage points. B uses 2.064 times
the mean latency and 3.140 times the mean tokens. B refuses less often, but this
does not establish higher correctness. Tokens are computational cost proxies;
no monetary price is assumed. All outcomes remain in assigned denominators.

Bridge resolution: A 645/1,646 (39.19%), B 574/1,550 (37.03%). Comparison resolution:
A 219/426 (51.41%), B 216/378 (57.14%). These slices are descriptive and do not
authorize subgroup routing or selective deployment. Full existing metrics and
termination reasons are in [the Phase 8 summary](phase8_v2_summary.json).

The primary run took 2 h 7 min 24 s, used 11,372,721 model-reported tokens, and had
one initial 61-second resource pause. The separate 100-question replay used zero
new model calls, search calls or tokens; its measured workload took 8.297 seconds.

## Frozen decision rule and limitations

The original 70-question run remains RAM-aborted and preserved. The fresh approved
replication excludes all original responses but reuses those question identities;
it is not an untouched holdout. It used an approved shared 512 MiB RAM prompt-cache
cap and amended recovery orchestration. Per the current analysis authorization,
the original abort and frozen SAP prevent confirmatory claims from this evidence.
No p-value is invented. The existing final allocation-only SRM check is an
integrity diagnostic, not an outcome significance test.

The frozen SAP's `Keep_A` fallback applies to invalid/inconclusive evidence. Formal
guardrail status remains **INCONCLUSIVE**. Point estimates exceed B's 3,000 mean-token
limit, 2x mean-token ratio and 2x p95-latency ratio (observed 2.571x). B's absolute
p95 is below 5 seconds, and observed operational errors are zero. These point
comparisons are not confidence-bound PASS/FAIL decisions. Token/time per-resolution
ratios are 3.195x/2.101x, above the frozen 2x cost proxy limits. No thresholds changed.

## Monitoring and demonstration

The user confirmed Prometheus and Grafana are mandatory. Existing cached image
digests are reused with memory caps (192/256 MiB), loopback host ports and no builds.
One provisioned Grafana dashboard (`o2-final`) shows historical traffic, resolution,
mean/p95 latency, tokens and operational errors. Prometheus historical metrics use
the `o2_historical_` prefix and gauges, not live counters. Frozen absolute guardrails
are visual references only. The separate `o2_live_service_up` panel performs cheap
health checks; it does not generate answers. API down is expected because Phase 8
stopped serving to free RAM. Resolution is offline EM/F1-based, not live user feedback.

Run from the repository in PowerShell:

```powershell
# Terminal 1: metrics exporter; no model loading or generation
uv run --locked python scripts/monitor.py

# Terminal 2: reused containers and lightweight validation
$env:O2_GRAFANA_ADMIN_PASSWORD = [guid]::NewGuid().ToString('N')
docker compose -f compose.yaml -f compose.monitoring.yaml up -d --no-build --pull never prometheus grafana
uv run --locked python scripts/smoke_monitoring.py
uv run --locked python scripts/final_analysis.py
# Grafana: http://127.0.0.1:3000/d/o2-final
# Prometheus: http://127.0.0.1:9090
# Exporter: http://127.0.0.1:9108/metrics

# Optional existing MLflow UI; no new runs or inference
uv run --locked mlflow ui --backend-store-uri "sqlite:///$((Get-Location).Path.Replace('\','/'))/.mlflow/mlflow.db" --host 127.0.0.1 --port 5000
```

Existing API reproduction commands are in README and the Phase 7/8 reports. Do not
rerun the final experiment to demonstrate the project. The dashboard and saved
replay provide a zero-inference demonstration.

## Audit, validation and publication

The repository has no complete official assignment document; the historical
roadmap explicitly identifies itself as proposed. This audit uses the explicit
Phase 9 requirements and the user's monitoring confirmation. Earlier data,
retrieval, serving, budgets, evaluation, power design, experiment integrity,
MLflow and DVC work is reused. No optional alerts or additional dashboards added.

Six targeted analysis/monitoring tests passed. The full suite passed **214 tests,
zero failures/errors/skips, in 104.89 seconds**, including real integrations.
Three warnings concern an existing TestClient deprecation, local-Qdrant fixture
indexes and host pytest-cache permissions; none failed a test. The monitoring
smoke passed, all **6,528 historical artifact hashes** matched, dataset/embedding
fingerprints matched, and the publication credential scan was clean. Evidence:
`phase9_validation.json`, `phase9_tests.xml`, `phase9_monitoring_smoke.json`.
Existing Phase 8 validation and its first host-environment failure remain preserved.

Phase 8 DVC upload is independent and must not be interrupted. Its first attempt
failed on four objects with network timeouts; a reduced-concurrency retry was
already running when Phase 9 began. Phase 8 is not fully published until cloud
verification and remote Git HEAD checks succeed. The waiting auto-publisher was
stopped to honor the new approval requirement; the uploader was left untouched.
Phase 8 remains staged separately from Phase 9. No commit or push is authorized
until the user approves the concrete validated changes.

Proposed separate commits:

- Phase 8: `feat: execute final randomized RAG A/B experiment`
- Phase 9: `feat: complete descriptive analysis and required monitoring`
