# Requirements compliance checklist

**Source limitation.** The official `mlops_projects_2026.pdf` was not available in the
project workspace when this checklist was written. It maps the official 12-item O2 roadmap
supplied with the assignment. Check it against the PDF before submission, especially the
common requirements and deliverable format.

Status key: **Done**; **Done, with limitation**; **Partial** (implemented but not
fully valid as specified).

| # | Requirement (O2 roadmap) | Status | Implementation | Evidence | Limitation |
| --- | --- | --- | --- | --- | --- |
| 1 | Project setup and data: repository, environment, HotpotQA, splits, corpus | Done | `src/rag_data/prepare.py`, `dvc.yaml`, `uv.lock` | [phase1_validation.md](../reports/phase1_validation.md), `reports/dataset_summary.json` | One malformed upstream supporting index excluded and documented |
| 2 | Retrieval: embeddings, Qdrant, retrieval evaluation | Done | `src/rag_data/retrieval.py`, `compose.yaml` | [phase2_retrieval.md](../reports/phase2_retrieval.md) | Evaluated on 50 development questions; no reranker |
| 3 | Classic RAG (A): single retrieval and generation | Done | `src/rag_data/classic.py`, `configs/prompts/classic_rag_v1.json` | [phase3_classic_rag.md](../reports/phase3_classic_rag.md) | — |
| 4 | Agentic RAG (B): search tool, adaptive queries, bounded loop | Done | `src/rag_data/agentic.py`, `configs/agentic_rag.json` | [phase4_agentic_rag.md](../reports/phase4_agentic_rag.md), [audit](../reports/phase4_audit.md) | Three audit defects found and fixed before publication |
| 5 | Offline evaluation: EM, F1, retrieval quality, agent performance, MLflow | Done | `src/rag_data/answer_eval.py`, `scripts/mlflow_tracking.py` | [phase5_offline_evaluation.md](../reports/phase5_offline_evaluation.md), MLflow `O2_RAG_Pilot` | One B token count missing in the pilot (lower bound disclosed) |
| 6 | A/B design: hypotheses, power analysis, thresholds, sample size | Done | `src/rag_data/experiment_design.py`, `configs/ab_experiment.yaml` | [phase6_experiment_design.md](../reports/phase6_experiment_design.md), [SAP](../reports/phase6_statistical_analysis_plan.json) | — |
| 7 | API serving and caching: FastAPI, sticky randomization, response cache, exposure logs | Done | `src/rag_data/serving.py`, `scripts/serve.py`, `scripts/serve_v2.py` | [phase7_serving.md](../reports/phase7_serving.md), `tests/test_serving.py` | — |
| 8 | Traffic simulation: simulated users, satisfaction events, final experiment | Done, with limitation | `src/rag_data/traffic.py`, `scripts/final_v2.py` | [phase8_ab_experiment.md](../reports/phase8_ab_experiment.md), [v1 abort](../reports/phase8_v1_aborted.md) | v1 aborted on RAM after 70; v2 reused those questions with a 512 MiB cache cap. Satisfaction is an EM/F1 proxy, not human feedback |
| 9 | Monitoring: Prometheus, Grafana, latency and token guardrails | Done | `src/rag_data/monitoring.py`, `scripts/monitor.py`, `compose.monitoring.yaml`, `monitoring/` | [phase9_final_report.md](../reports/phase9_final_report.md), [dashboard](evidence/grafana_dashboard.png), [targets](evidence/prometheus_targets.png) | Experiment metrics are historical; only service health is live |
| 10 | Statistical analysis: z-test, Welch t-tests, SRM, confidence intervals, question-type analysis | **Partial** | `scripts/exploratory_statistics.py`, `src/rag_data/final_analysis.py` | [phase12_exploratory_statistics.json](../reports/phase12_exploratory_statistics.json), [final_decision.md](../reports/final_decision.md) | Every test is computed as pre-registered, but only as **exploratory** results: the abort invalidates confirmatory inference. No superiority or equivalence claimed |
| 11 | CI/CD and reproducibility: Docker, GitHub Actions, regression tests, versioning | Done | `.github/workflows/ci.yml`, `compose*.yaml`, DVC, `uv.lock` | [phase11_verification.md](../reports/phase11_verification.md), [Actions run](https://github.com/younes285/MLPOS_O2/actions/runs/50700332405) | No custom images (pinned upstream images only); real-LLM tests run locally, not in CI |
| 12 | Final decision and documentation | Done | — | [final_report.md](../reports/final_report.md), [final_decision.md](../reports/final_decision.md), [demo runbook](demo_runbook.md), [defence Q&A](defence_qa.md) | — |

## Cross-cutting checks

| Check | Result |
| --- | --- |
| Reproducibility | uv lockfile; pinned model digest, prompts and seeds; 6,528 artifact hashes and frozen sources verified (`scripts/verify_phase11.py`) |
| Data versioning | 9 DVC targets; `dvc status --cloud --remote dagshub` reports in sync (2026-12-21) |
| Experiment tracking | MLflow: 6 experiments, 17 runs; final experiment `O2_RAG_Final_AB_v2` ([screenshot](evidence/mlflow_final_v2_all_run.png)) |
| Tests | 214 passed locally with real Qdrant and Ollama ([JUnit](../reports/phase11_tests.xml)); CI green ([screenshot](evidence/github_actions_run.png)) |
| Security | gitleaks full history clean; credentials only in ignored `.dvc/config.local`; all ports bound to localhost |

## Missing or not fully met

1. **Confirmatory statistical inference**: not achievable with this data (item 10).
2. **Official PDF not checked**: any common requirement or deliverable not in the roadmap
   above (for example report length, a slide deck or a video) has not been verified.
