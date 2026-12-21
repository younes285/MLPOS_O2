# rag-ab-testing-mlops

Official GitHub repository: [younes285/MLPOS_O2](https://github.com/younes285/MLPOS_O2).
The local project directory and Python package retain the name `rag-ab-testing-mlops`.

University project O2: an A/B test of Classic RAG (A, one retrieval and one generation)
against Agentic RAG (B, a bounded search-tool agent) on HotpotQA multi-hop questions, with
the full MLOps lifecycle: DVC/DagsHub, MLflow, a FastAPI router with sticky randomization,
Prometheus/Grafana, Docker Compose and GitHub Actions.

**Outcome.** Across 4,000 randomized questions, B resolved 40.98% against A's 41.70%
(−0.72 pp), with 3.14× the tokens and 2.57× the p95 latency. **Classic RAG stays the default.**
The results are descriptive only, because the first run aborted on memory; the
pre-registered tests are reported as exploratory numbers.

| Start here | |
| --- | --- |
| [Final report](reports/final_report.md) | architecture diagrams, design, results, limitations |
| [Final decision](reports/final_decision.md) | decision rule, guardrails, exploratory tests |
| [Demo runbook](docs/demo_runbook.md) | timed 10-minute live demo with fallbacks |
| [Defence Q&A](docs/defence_qa.md) | 20 technical questions |
| [Requirements checklist](docs/requirements_compliance.md) | official roadmap mapped to evidence |
| [Evidence](docs/evidence/) | Grafana, Prometheus, MLflow and GitHub Actions screenshots; rehearsal log |

```mermaid
flowchart LR
    client[Client] --> router[FastAPI router<br/>sticky sha256 assignment]
    router -->|A| classic[Classic RAG]
    router -->|B| agentic[Agentic RAG]
    classic & agentic --> retr[Hybrid retriever<br/>BM25 + BGE, RRF, K=8] --> qdrant[(Qdrant)]
    classic & agentic --> llm[Ollama qwen2.5 3B]
    router --> store[(SQLite cache and exposures)]
    exporter[Exporter] --> prom[Prometheus] --> grafana[Grafana]
```

Phase history: data (1), retrieval (2), Classic RAG (3), Agentic RAG (4), offline evaluation
with MLflow (5), experiment design (6), serving (7), the 4,000-question experiment (8),
analysis and monitoring (9), statistics (10), CI/CD (11) and final documentation (12).
Sections below are ordered newest first.

## CI/CD, reproducibility and operations (Phase 11)

Evidence: [Phase 11 verification report](reports/phase11_verification.md).

**CI** ([.github/workflows/ci.yml](.github/workflows/ci.yml), on push to `main`, pull requests
and manual dispatch). Four independent jobs; any failure fails the run:

| Job | Checks |
| --- | --- |
| Lockfile and lint | `uv lock --check`; ruff correctness rules ([ruff.toml](ruff.toml)) |
| Unit and mocked integration tests | `uv sync --locked`; `pytest -m "not requires_data"`; JUnit artifact |
| Compose validation and container smoke test | `compose config`, missing-password refusal, `promtool check config`, dashboard JSON, pinned Qdrant health |
| Secret scan | gitleaks over full history with [.gitleaks.toml](.gitleaks.toml) |

CI never restores DVC data, downloads models or calls an LLM. Tests marked `requires_data`
(DVC-restored data) are deselected there, and real Ollama/Qdrant tests report as skipped
unless `O2_INTEGRATION=1`. Run both locally. There is no image publishing or deployment:
the project uses pinned upstream images only.

**Reproduce** (Windows PowerShell; see the Phase 1 section for workspace-local caches):

```powershell
uv sync --locked                      # Python 3.11 and locked dependencies
uv run --locked dvc pull --remote dagshub   # needs DagsHub credentials in .dvc/config.local
docker compose up -d qdrant           # 127.0.0.1:6333, named volume qdrant_storage
ollama pull qwen2.5:3b-instruct-q4_K_M  # frozen digest 357c53fb659c...
$env:PYTHONPATH = 'src'
uv run --locked python scripts/verify_phase11.py   # artifact, frozen-source, fingerprint checks
uv run --locked python scripts/exploratory_statistics.py   # pre-registered tests, exploratory only
```

Frozen inputs: dataset fingerprint `5fcc49d0...` (`reports/dataset_summary.json`), embedding
manifest (`artifacts/retrieval/manifest.json`), model digest (`configs/ab_experiment.yaml`),
versioned prompts (`configs/prompts/*_v1.json`), seed 42 and assignment salts in `configs/`.

**Tests**

```powershell
uv run --locked pytest -m "not requires_data" -rs   # CI-equivalent, no data needed
$env:O2_INTEGRATION = '1'; uv run --locked pytest -q -rs   # full suite: Qdrant + Ollama running
```

**Services and health.** The API runs on the host. `scripts/serve.py` is the Phase 7 service
on port 8000; `scripts/serve_v2.py` is the final capped runtime on port 8001, which monitoring
probes. Health: API `/health` and `/ready`, Qdrant `http://127.0.0.1:6333/readyz`, Ollama
`http://127.0.0.1:11434/api/version`, exporter `http://127.0.0.1:9108/health`, Prometheus
`http://127.0.0.1:9090/-/ready`, Grafana `http://127.0.0.1:3000/api/health`. All ports bind to
127.0.0.1. Stop with `docker compose -f compose.yaml -f compose.monitoring.yaml stop` (keeps volumes).

**Troubleshooting**

- *Git "dubious ownership"*: `git config --global --add safe.directory <repo path>`.
- *Frozen hash mismatch after checkout*: three frozen files are checked out with CRLF by
  `.gitattributes`. Re-checkout them; do not edit or renormalize them.
- *Grafana fails to start*: set `$env:O2_GRAFANA_ADMIN_PASSWORD` to a temporary value first.
- *pytest `PermissionError` in temp directories on Windows*: add `--basetemp <writable dir>`.
- *`api` shows 0 in Grafana*: expected while the API is stopped; start `scripts/serve_v2.py`.
- *DVC authentication errors*: credentials belong only in ignored `.dvc/config.local`.

## Phase 8 completed experiment

See [the full report](reports/phase8_ab_experiment.md),
[machine-readable results](reports/phase8_v2_summary.json), and
[integrity checks](reports/phase8_v2_validation.json).

| Variant | Assigned/completed | Resolved | Resolution | EM | Mean F1 | Mean latency | Mean tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A: Classic RAG | 2,072 | 864 | 41.70% | 37.84% | 0.4838 | 1.098 s | 1,399.71 |
| B: Agentic RAG | 1,928 | 790 | 40.98% | 37.29% | 0.4805 | 2.267 s | 4,394.46 |

All 4,000 questions received only their sticky assigned variant, with no primary
cache hits, duplicates, lost outcomes, operational failures or budget violations.
There were 3,786 answered, 198 refused and 16 invalid outputs; every assigned unit
remains in its denominator. Complete model-reported consumption was **11,372,721 tokens**.
Primary wall time was **2 h 7 min 24 s**; the single 61-second pause was the initial
resource-stability check. All **208 final tests passed**, including real integrations.
The first host-context test failure and its correction are retained in the report.

The separate 100-question replay consumed zero new model tokens/calls and is excluded
from the primary sample. The final SRM allocation check found no anomaly at the
preplanned .001 threshold. No final outcome hypothesis test or deployment recommendation
was performed in Phase 8. Phase 9 retains descriptive-only analysis and recommends A operationally; satisfaction is an EM/F1 proxy, not human feedback.

The original 70-question RAM-aborted run remains preserved. The user approved a fresh
4,000-question replication and a shared **512 MiB backend RAM prompt-cache cap** before
primary exposure; weights, prompts, context, sampling, resolution thresholds, scientific
guardrails and statistical tests stayed unchanged. The capped runtime and resource
pause/resume protocol are versioned. Prior exposure of 70 questions is disclosed, and
their old results are excluded: this is a fixed-benchmark replication, not a wholly
untouched holdout. Historical/pilot timings used different runtime cache conditions.

```powershell
$env:PYTHONPATH = 'src'
uv run --locked dvc pull --remote dagshub
uv run --locked python scripts/verify_v2.py --snapshot
uv run --locked python scripts/report_v2.py
```

Snapshots: `artifacts/phase8.dvc` (original abort),
`artifacts/phase8_recovery_review.dvc` (preservation archive/diagnostics), and
`artifacts/phase8_v2.dvc` (completed experiment, trajectories, resources, tests and
MLflow backup). `O2_RAG_Final_AB_v2` has separate A/B/overall MLflow runs; all prior
experiments remain intact. The local API was stopped after replay to release memory
for final validation. Do not regenerate manifests or rerun completed primary requests.

## Phase 7 serving

See [the serving report](reports/phase7_serving.md) for API examples, SQLite schema,
deadline/restart semantics, cache provenance and actual validation evidence.

```powershell
$env:PYTHONPATH = 'src'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
uv run --locked python scripts/serve.py
# Another shell: GET /health, /ready, /experiment, /docs on http://127.0.0.1:8000
$env:O2_INTEGRATION = '1'
uv run --locked pytest -q --junitxml=artifacts/phase7_tests.xml
uv run --locked python scripts/smoke_serving.py
```

`POST /questions` accepts only request_id, user_id, question_id and question.
The `original` result preserves inference measurements; cache-hit delivery counters
are zero. Duplicate deliveries never become independent observations. Runtime SQLite,
local memory and credentials stay ignored; share reviewed snapshots through DVC.
Historical authorization is recorded in `configs/phase78_authorization.json`.
The later explicit Phase 8 approvals and the capped-runtime amendment are recorded
in `configs/recovery_v2.json`, `configs/backend_memory_v2.json` and the Phase 8 reports.
Any further experiment requires a new instruction. Phase 9 uses existing results only.

## Phase 6 proposed experiment design and power analysis

This section preserves the historical planning proposal. Later user approvals and
the version-2 runtime amendment govern the completed Phase 8 experiment above.

The proposed design is `o2_rag_ab_v1`: one unique question per unique simulated
user, 50/50 sticky user assignment, fixed horizon of **4,000 total requests**.
It is a future independent-arm experiment, not another paired pilot run.
The resolution rule and both RAG pipelines remain frozen.

The pilot baseline is 38%, with an observed B gain of 2.6667 percentage points.
That uncertain gain would need 10,534 total units for 80% power; the available
4,000 provide about 40.8% power. At 4,000, the 80%-power MDE is about 4.34 points.
The proposed practical target is +5 points, with about 89.7% planned power.
All assumptions, sensitivity results and capacity limitations are in the
[Phase 6 design](reports/phase6_experiment_design.md) and
[power calculations](reports/phase6_power_analysis.json).

```powershell
uv sync --locked
uv run --locked python scripts/power_analysis.py
uv run --locked python scripts/power_sensitivity.py
uv run --locked python scripts/power_analysis.py --check
$env:O2_INTEGRATION = '1'
uv run --locked pytest -q --junitxml=artifacts/phase6_tests.xml
uv run --locked python scripts/verify_experiment_design.py
uv run --locked python scripts/report_experiment_design.py
uv run --locked python scripts/track_experiment_design.py
# Include the assigned MLflow run identifier in the rendered report, then snapshot.
uv run --locked python scripts/report_experiment_design.py
uv run --locked python scripts/track_experiment_design.py --snapshot
```

Statsmodels 0.14.6 is pinned. The main pooled-null/unpooled-alternative normal
power calculation is checked against a documented formula and an arcsine sensitivity
method. The machine-readable [analysis plan](reports/phase6_statistical_analysis_plan.json)
and [proposed configuration](configs/ab_experiment.yaml) define primary/secondary tests,
confidence intervals, SRM checks, type interaction/multiplicity, guardrails, stopping,
cost proxies and a future cache protocol. They do not implement those future services.

**Approval is still required.** Proposed B limits are p95 latency ≤5 seconds,
mean tokens ≤3,000, both B/A resource ratios ≤2, and operational error rate ≤1%
with B−A ≤1 percentage point. Pass/fail/inconclusive rules include simultaneous
intervals and missing telemetry. The pilot's B resource point estimates exceed
the proposed limits; they were not selected to guarantee a pass.

`O2_RAG_Experiment_Design` stores design-only MLflow results, separate from pilot
and historical experiments. Its run record is in `reports/phase6_mlflow.json`.
Prior pipeline and dataset fingerprints are preserved; only the design dependency
lock changes. Phase 5's historical freeze/lock record is not rewritten. Design
verification handles this distinction; use the Phase 5 Git revision/lock when
reproducing the original pilot environment.

The local design MLflow snapshot and test/preservation evidence are DVC-tracked:

```powershell
uv run --locked dvc pull artifacts/phase6.dvc --remote dagshub
uv run --locked dvc status artifacts/phase6.dvc --cloud --remote dagshub
```

No final candidate sampling/inference, A/B router, answer cache, traffic simulator,
final significance tests or deployment decision is executed in Phase 6. All design
and guardrail approval flags remain false until the user approves them before Phase 7.

## Phase 5 offline pilot evaluation and MLflow

The approved Phase 4 pipelines are frozen and compared on the existing 150 pilot
questions (120 bridge, 30 comparison). This is a paired offline study with sequential,
alternating AB/BA order, identical model/retrieval/context settings and three warmups
per variant. The resolution rule remains `EM == 1 or F1 >= 0.8`. Failures remain in
the denominator. Candidate question content is never loaded by the pilot evaluator.

MLflow 3.7.0 uses persistent local SQLite at `.mlflow/mlflow.db` and artifacts under
`.mlflow/artifacts`. SQLAlchemy is constrained to its compatible 2.0 series; `uv.lock`
pins the environment. No MLflow training or model registration is performed.

```powershell
uv sync --locked
$env:O2_INTEGRATION = '1'
uv run --locked pytest -q --junitxml=artifacts/phase5_tests.xml
uv run --locked python scripts/offline_evaluation.py import-development
uv run --locked python scripts/offline_evaluation.py freeze
uv run --locked python scripts/offline_evaluation.py smoke
uv run --locked python scripts/offline_evaluation.py evaluate
uv run --locked python scripts/verify_phase5.py
uv run --locked python scripts/report_offline.py
# Re-log reports/artifacts without repeating inference.
uv run --locked python scripts/offline_evaluation.py log-results
# Add token-completeness metadata and make a consistent database/artifact snapshot.
uv run --locked python scripts/snapshot_tracking.py
# Optional local inspection UI; keep this running in a separate terminal.
uv run --locked mlflow ui --backend-store-uri "sqlite:///$((Get-Location).Path.Replace('\','/'))/.mlflow/mlflow.db" --host 127.0.0.1 --port 5000
```

`O2_RAG_Pilot` contains separate A/B runs. Eight earlier retrieval/development runs
are imported into `O2_RAG_Development`, tagged historical with their original pipeline
state. Historical and pilot results are never pooled. The UI shows recorded metrics,
parameters, predictions, trajectory summaries and reports; IDs are recorded in
`reports/phase5_mlflow.json` and `reports/phase5_development_import.json`.

The freeze binds approved pipeline sources/configurations, prompt hashes, model
digest/runtime, dataset/pilot/embedding fingerprints, inference packages, hardware,
evaluator code and lockfile. Requests are saved and fsynced individually. The same
command resumes compatible completed responses, including failures, without repeating
them. A different freeze after pilot exposure requires an explicit new study approval.
Do not tune pipelines using pilot outcomes.

See [the Phase 5 report](reports/phase5_offline_evaluation.md),
[compact measured results](reports/phase5_evaluation.json) and
[validation evidence](reports/phase5_validation.json). Full predictions, observable
trajectories, smoke/session evidence, raw logs, distributions for Phase 6 and a consistent
MLflow database/artifact snapshot are DVC-tracked under `artifacts/phase5`:

```powershell
uv run --locked dvc pull artifacts/phase5.dvc --remote dagshub
uv run --locked dvc status artifacts/phase5.dvc --cloud --remote dagshub
```

Restore DVC artifacts before inspecting/re-logging on another machine. SQLite snapshot
artifact URIs retain their original workspace location; on another path, use
`log-results` and `import-development` to build a fresh local tracking store from the
versioned results, without inference. Do not commit `.mlflow` databases or generated
pilot predictions directly to Git. The optional consistency study is omitted to bound
local GPU/runtime use. Power analysis, final hypothesis tests and experiment traffic
remain outside Phase 5.

## Phase 4 Agentic RAG (Variant B)

The agent uses the same pinned Ollama model and hybrid K=8 global retriever as A.
A plain Python controller permits only `search` and `final_answer`, with at most
three searches and four model calls. Request deadlines, per-call timeouts, context
limits and a cumulative 20,000-token budget are enforced. Late outputs are unresolved;
late worker results cannot change the request's evidence or returned response.

With the existing Ollama model installed and populated Qdrant running:

```powershell
uv run --locked python scripts/agentic_rag.py ask --question "Who directed the film Jaws?"
# Saves real smoke results and a runtime estimate using hand-written questions.
uv run --locked python scripts/agentic_rag.py smoke
# Saves smoke evidence and warmups, then alternates AB/BA order for all 50 development IDs.
# Run 3 is the corrected implementation; historical runs 1 and 2 remain preserved.
uv run --locked python scripts/agentic_rag.py evaluate --run 3
uv run --locked python scripts/agentic_rag.py trajectory --question-id 5a7e035d5542997cc2c474f6
$env:O2_INTEGRATION = '1'
uv run --locked pytest -q --junitxml=artifacts/phase4_tests.xml
uv run --locked python scripts/verify_phase4.py
uv run --locked python scripts/report_agentic.py
```

The same run number resumes completed requests only when the full configuration,
artifact fingerprints, model/runtime, evaluator version and hardware match. Completed
failures stay in the denominator. An incompatible configuration creates a separate
run identity; copying incompatible results into it is rejected. A torn final log line
is preserved separately before recovery; interior corruption and duplicates are rejected.

The [Phase 4 report](reports/phase4_agentic_rag.md) compares corrected A/B metrics,
question-type slices, efficiency, failure analysis and the historical measurements.
Machine-readable outputs are `reports/phase4_evaluation.json`, `phase4_predictions.json`,
`phase4_trajectories.jsonl` (steps), and `phase4_trajectory_summaries.jsonl` (standalone
requests with final outputs, termination reasons, totals and all steps). The
[validation record](reports/phase4_validation.json) verifies recomputed metrics and hashes.

Raw paired logs, historical exports/source, smoke estimates, warmup/session records
and preservation hashes are DVC-tracked under `artifacts/phase4`. Restore them without
rerunning inference:

```powershell
uv run --locked dvc pull artifacts/phase4.dvc --remote dagshub
uv run --locked dvc status artifacts/phase4.dvc --cloud --remote dagshub
```

Keep the local DVC authentication setup described below. Do not recreate datasets,
embeddings or the model merely to inspect results. Phase 4 does not evaluate pilot
or candidate questions; its integrity checks only hash those files. Phase 5 uses
the pilot split as described above.

## Phase 3 Classic RAG (Variant A)

Requires the restored Phase 2 artifacts, a running and indexed Qdrant, and
[Ollama](https://ollama.com). One question triggers one retrieval and one LLM call.

```powershell
docker compose up -d --wait --wait-timeout 180
ollama pull qwen2.5:3b-instruct-q4_K_M
uv run --locked python scripts/classic_rag.py smoke
uv run --locked python scripts/classic_rag.py ask --question "Who directed the film Jaws?"
uv run --locked python scripts/classic_rag.py evaluate
$env:O2_INTEGRATION = '1'
uv run --locked pytest -q -p no:cacheprovider --basetemp=.dvc/tmp/pytest-phase3 --junitxml=artifacts/phase3_tests.xml
uv run --locked python scripts/report_classic.py
```

Add `--mode dense` to use the retained dense retriever. `configs/classic_rag.json` pins the
model, tokenizer, context window and token budget; a different installed model digest is
rejected. Evaluation opens only the 50 development questions and passes only question text
to the pipeline. Predictions and metrics are saved as JSON under `reports/`.

Measured on the 50 development questions: Exact Match 0.34, F1 0.48, resolution rate 0.38,
mean latency 1,171 ms (p95 1,916 ms) and 1,422 tokens per question. See
[the Phase 3 report](reports/phase3_classic_rag.md) for slices, error analysis and limitations.

## Phase 2 retrieval

Use the Phase 1 environment and restoration commands below first. Docker Desktop
must be running. Execute from the repository root:

```powershell
uv sync --locked
docker compose up -d --wait --wait-timeout 180
uv run --locked python scripts/retrieval_pipeline.py embed --batch-size 64
uv run --locked python scripts/retrieval_pipeline.py index
uv run --locked python scripts/retrieval_pipeline.py search --mode dense --query "Who directed the film Jaws?" --top-k 8
uv run --locked python scripts/retrieval_pipeline.py search --mode hybrid --query "Who directed the film Jaws?" --top-k 8
uv run --locked python scripts/retrieval_pipeline.py evaluate
$env:O2_INTEGRATION = '1'
uv run --locked pytest -q -p no:cacheprovider --basetemp=.dvc/tmp/pytest-phase2 --junitxml=artifacts/phase2_tests.xml
uv run --locked python scripts/report_retrieval.py
# After selection, this uses the shared configuration by default:
uv run --locked python scripts/retrieval_pipeline.py search --query "Who directed the film Jaws?"
```

Model weights cache in ignored `.model-cache`; generated chunks/vectors/manifest
in ignored `artifacts/retrieval`; Docker uses the persistent `qdrant_storage` named
volume. Compose images are pinned by version and verified image digest.
Qdrant listens only on localhost:6333. The readiness companion checks
`/readyz`; `docker compose up --wait` waits for it. No credentials are needed for
this loopback development service. Use `docker compose stop` to stop while retaining data.

`configs/retrieval.json` pins BGE revision, dimensions, token budget, batch size,
query instruction and candidate/fusion settings. Deterministic sentence windows
preserve document IDs and sentence indices; oversized sentences use character-preserving
word/character fragments. Every embedding input includes titles and is checked against
the tokenizer limit; no silent truncation. Embeddings are unit normalized. PyTorch
performs a CUDA allocation check and records the actual runtime/device; otherwise
CPU fallback and reason are recorded. No evaluation annotations enter embedding inputs.

The artifact manifest binds collection name to corpus/config/chunk/vector hashes.
Embedding-configuration or artifact mismatches are rejected. Candidate counts,
query instruction and RRF settings can change without regenerating document vectors;
the evaluation report records the actual retrieval parameters. UUIDv5 point IDs make upserts
idempotent; indexing verifies count and all chunk mappings and repeats upserts.
Original-document grouping prevents repeated chunks from consuming retrieval ranks.
R1 requests top-K cosine dense groups directly. R2 requests the configured dense
and BM25 candidate pools, then fuses their document ranks with RRF.
BM25 tokenization is lowercase Unicode word tokens without stemming/stopword removal.
Both modes use the full global corpus. `Retriever.search(query, top_k=8)` returns
document IDs, titles, text, ranks, scores and metadata, rejects invalid inputs and
overlong queries, and raises `RetrievalError` on embedding/service failure.

Evaluation reads only the 50 development questions. Each mode has three warmups;
mode execution order alternates per question. A top-10 search supplies unique-document
prefixes for K=3/5/8/10, so latency is shared across K for a given query/mode and
includes embedding, network search and fusion but excludes model/BM25 initialization.
Precision uses denominator K (including when fewer than K results exist), recall uses
unique required document IDs, MRR uses first relevant rank within K, and all-support
hit requires every supporting document. Report overall, bridge and comparison means;
latency p95 uses NumPy linear percentile. This is a single-pass development benchmark,
not a final end-to-end RAG experiment. Neither pilot nor candidate-pool questions
are opened by evaluation. Structured JSON is retained for later MLflow integration;
no existing MLflow service is assumed. R3 is optional and has not been implemented.
`report_retrieval.py` produces the comparison report and versioned provisional
selection only when evaluation results and a full test report without skips exist.
Without `O2_INTEGRATION=1`, the three populated-collection tests are intentionally skipped.

The measured provisional selection is **hybrid K=8**: Recall 0.89, Precision 0.2225,
MRR 0.9207, all-support hit 0.78, mean latency 344.65 ms and p95 457.53 ms.
Dense K=8 is much faster (40.46 ms mean), with Recall 0.87, MRR 0.97 and
all-support hit 0.74. Hybrid gains two complete-support questions out of 50 at
about 304 ms additional retrieval latency, while reducing early-rank MRR.
This choice prioritizes complete multihop support and is provisional; it is not
evidence of a statistically established general advantage. All K values and
bridge/comparison slices are in [the Phase 2 report](reports/phase2_retrieval.md).

The populated collection has 39,449 vectors from 39,369 documents, dimension 384,
and zero input truncations. Qdrant currently reports zero HNSW-accelerated vectors
under its default thresholds; the complete stored collection is searched using
plain cosine scanning. The portable pinned Windows PyTorch build is CPU-only;
the actual run used eight CPU threads, with physical GPU detection recorded separately.
Optional reranking is omitted to bound this CPU run and initial download costs.

Embedding artifacts are tracked by `artifacts/retrieval.dvc` (96,339,982 bytes,
three files); model weights remain an ignored, revision-pinned download cache.
After generating or restoring artifacts, explicitly check their DVC target:

```powershell
uv run --locked dvc add artifacts/retrieval
uv run --locked dvc push artifacts/retrieval.dvc --remote dagshub
uv run --locked dvc status artifacts/retrieval.dvc --cloud --remote dagshub
# Fresh checkout: restore baseline data plus the embedding artifacts.
uv run --locked dvc pull data/raw.dvc dvc.yaml artifacts/retrieval.dvc --remote dagshub
uv run --locked python scripts/retrieval_pipeline.py index
```

Explicit targets avoid missing an untracked pointer during initial DVC discovery.
Qdrant storage is regenerated from the versioned vectors rather than committed.

## Reproduce Phase 1

Requires Git and uv. From this directory, in PowerShell:

```powershell
# Workspace-local caches avoid restricted user-profile directories.
$env:UV_CACHE_DIR = Join-Path (Split-Path (Get-Location)) '.uv-cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path (Split-Path (Get-Location)) '.uv-python'
$env:DVC_SITE_CACHE_DIR = Join-Path (Get-Location) '.dvc-site-cache'
$env:DVC_NO_ANALYTICS = 'true'
$env:DVC_GLOBAL_CONFIG_DIR = Join-Path (Get-Location) '.dvc-user-config'
$env:DVC_SYSTEM_CONFIG_DIR = Join-Path (Get-Location) '.dvc-system-config'
uv python install 3.11
uv sync --locked
# If DVC cannot open its default state SQLite database, persist a workspace-local
# state path in the ignored local config. This preserves the artifact cache and auth.
uv run --locked dvc config --local core.site_cache_dir "$((Get-Location).Path)/.dvc-site-cache"
uv run --locked pytest -q
# First acquisition downloads the immutable source if absent, then validates all records.
uv run --locked python src/rag_data/prepare.py
# Raw source is versioned independently; preprocessing outputs are tracked by the DVC stage.
uv run --locked dvc add data/raw
uv run --locked dvc repro
uv run --locked dvc status
```

DVC is initialized with default remote `dagshub` at
`https://dagshub.com/younes285/MLPOS_O2.dvc`. To restore data on another machine,
use the commands below, or download the pinned source and regenerate as above.
`dvc repro --force` reruns the complete preprocessing stage using the local preserved raw file.
The DVC configuration directories above isolate this project from inherited machine/user
remotes. During Phase 1 an unrelated global DagsHub remote was discovered; it is not
used. Phase 1.1 uses the explicitly configured project remote `dagshub`.

## Phase 1.1: restore from DagsHub

After cloning the GitHub repository, set the workspace-local environment variables
above and run `uv sync --locked`. The committed `.dvc/config` contains only the
remote name and endpoint. Authentication belongs in ignored `.dvc/config.local`,
never in `.dvc/config`, a committed URL, source code, reports or shell history.
For an interactive restore, configure Basic authentication locally and request a
hidden password prompt (enter your DagsHub access token when prompted):

```powershell
uv run --locked dvc remote modify --local dagshub auth basic
uv run --locked dvc remote modify --local dagshub user YOUR_DAGSHUB_USERNAME
uv run --locked dvc remote modify --local dagshub ask_password true
uv run --locked dvc pull --remote dagshub
uv run --locked dvc status
uv run --locked dvc status --cloud --remote dagshub
```

For unattended verification, provision credentials in `.dvc/config.local` through
your local credential setup. Do not commit that file or put a literal token into
a command. Existing local authentication is preserved by these project changes.

```powershell
git check-ignore -v .dvc/config.local AGENTS.md MEMORY.md
uv run --locked python scripts/verify_dvc_restore.py --remote dagshub
```

The verification script checks local/remote synchronization, then creates an ignored
temporary workspace under `.dvc/tmp` containing only metadata, code and local
authentication. It downloads the datasets into an independent initially empty cache,
checks all five raw/processed SHA-256 fingerprints and the combined fingerprint,
validates split/corpus/support mappings, and confirms restored local/cloud DVC status.
It does not copy existing dataset files/cache or regenerate the dataset as a substitute
for downloading. The temporary workspace, cache and credential copy are removed on exit.
The original working data and cache are preserved. DVC error output is withheld by
the script to prevent accidental credential disclosure; failures return a nonzero exit.

Verified on 2026-12-19: local/remote synchronization and independent empty-cache
restoration passed; all five dataset files and the combined SHA-256 fingerprint
matched. Restored data contains 4,200 questions, 39,369 corpus documents and
10,194/10,194 available supporting facts. All 22 tests passed. The ignored temporary
workspace was removed, and credential-value checks found no configured secrets in
publication files or existing Git objects. See [restoration evidence](reports/phase11_restoration.json).

## Source and attribution

HotpotQA by Yang, Qi, Zhang, Bengio, Cohen, Salakhutdinov and Manning (EMNLP 2018):
[paper](https://aclanthology.org/D18-1259/), [official homepage](https://hotpotqa.github.io/).
Data is distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/);
derived dataset artifacts retain this license and attribution. Wikipedia paragraphs retain
their source titles. The raw source is the authors' [Hugging Face mirror](https://huggingface.co/datasets/hotpotqa/hotpot_qa),
configuration `distractor`, split `validation`, pinned at commit
`1908d6afbbead072334abe2965f91bd2709910ab`. `source.json` records its exact URL,
revision, original record count, byte size and SHA-256. The original CMU host failed DNS
resolution during this implementation, so the authors' immutable mirror is used.

## Selection and corpus contracts

Questions are sorted by source ID before shuffling with a local Python random generator,
seed 42. Hamilton largest-remainder allocation selects 4,200 questions proportionally
by bridge/comparison type. Development (50), pilot (150), then candidate pool (4,000)
receive proportional allocations from the remaining selected records. Rounding can
move an individual split's type count by one question. All source IDs are validated for uniqueness.
Allocation uses the eligible source population. One original bridge question,
`5ae61bfd5542992663a4f261`, cites sentence 902 of a five-sentence paragraph.
It is excluded before sampling and recorded in `reports/source_exclusions.json`;
the raw source is preserved unchanged. No annotations are repaired or invented.

`data/raw/` preserves the downloaded Parquet bytes. `data/processed/` contains separate
question files and one global `corpus.json`. Future variants must both search this
entire corpus, including distractors, rather than receiving question-specific contexts.
Questions retain associated document IDs and supporting facts with title, original
zero-based sentence index and document ID. They also retain answers and type labels.
Do not expose these evaluation fields to a retriever or inference prompt.

A corpus document is one original paragraph, not a complete Wikipedia article. Exact
identity is defined as the original sentence-string array, without whitespace normalization
or sentence resegmentation. SHA-256 of its canonical UTF-8 JSON determines its document
ID and deduplication key. Identical arrays under multiple titles retain every title alias;
different paragraphs with the same title remain separate. Original sentence indices are
preserved. Corpus records contain only document ID, content hash, titles and indexed
sentences. No answer, type or supporting-fact annotations are added to document content.
Answers may naturally occur in Wikipedia text.

Question subsets are disjoint; their associated Wikipedia documents can overlap by design.
The global corpus is transductive over all selected questions as specified, which must be
kept in mind when interpreting future experiments.

## Validation and artifacts

The pipeline validates raw schema, IDs, types, nonempty questions/answers and source
support indices; then validates sizes, disjointness, corpus identity, hashes, mappings
and complete supporting-fact coverage. It rebuilds from reversed raw order and compares
the complete results to verify seed-42 reproducibility. Existing raw data must match
the recorded checksum. Pytest includes negative validation cases and an offline Parquet
pipeline roundtrip with tamper detection.

`reports/dataset_summary.json` contains actual counts, type distributions, paragraph
deduplication counts, supporting coverage, artifact SHA-256 fingerprints and a combined
dataset fingerprint. JSON serialization is canonical, sorted, UTF-8 with a final newline.
`source.json`, code, tests, `uv.lock`, DVC pointers and summary belong in Git;
raw and processed datasets belong in DVC. DVC uses its own content hashes in addition
to the SHA-256 dataset fingerprints. DagsHub stores the DVC data; credentials remain
local in ignored `.dvc/config.local`. GitHub stores configuration, pointers and reports.

## Verified dataset statistics

The preserved source has 7,405 questions (5,918 bridge / 1,487 comparison),
27,452,575 bytes. After excluding the invalid source reference, 7,404 questions are eligible.

| Split | Questions | Bridge | Comparison |
| --- | ---: | ---: | ---: |
| Development | 50 | 40 | 10 |
| Pilot | 150 | 120 | 30 |
| Candidate pool | 4,000 | 3,196 | 804 |
| Selected total | 4,200 | 3,356 | 844 |

41,819 paragraph occurrences become 39,369 unique corpus documents
(39,360 distinct Wikipedia titles). All 10,194 selected supporting facts resolve
to available original sentences: 100% coverage. Split IDs are disjoint.
The combined SHA-256 fingerprint is
`5fcc49d07a213596f311580941b2ade0889c1af7ac9e641be2ec695bad9f3843`.
Per-file fingerprints are in the summary report.

## Final analysis and monitoring (Phase 9)

See [the final report](reports/phase9_final_report.md) for the architecture,
full comparison, statistical limitations, operational decision and demonstration.
The completed experiment is descriptive-only under the current analysis protocol.
Keep Classic RAG as the operational default; no statistical superiority or
selective-deployment claim is made. B used 3.14x mean tokens and 2.06x mean latency,
with resolution 0.724 percentage points lower. Frozen guardrails remain unchanged.

Prometheus and one Grafana dashboard distinguish historical experiment metrics
from live service health. Cached, digest-pinned images are reused without builds.
The API remains intentionally stopped; monitoring never invokes generation.

```powershell
# Terminal 1
uv run --locked python scripts/monitor.py
# Terminal 2
$env:O2_GRAFANA_ADMIN_PASSWORD = [guid]::NewGuid().ToString('N')
docker compose -f compose.yaml -f compose.monitoring.yaml up -d --no-build --pull never prometheus grafana
uv run --locked python scripts/smoke_monitoring.py
uv run --locked python scripts/final_analysis.py
# Open http://127.0.0.1:3000/d/o2-final or http://127.0.0.1:9090
```

Phases 8 and 9 were published as separate commits after DagsHub cloud verification
(`reports/phase8_versioning.json`); local and remote HEADs matched.
