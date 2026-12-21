# 10-minute live demo runbook

Shell: Windows PowerShell, run from the repository folder. Every command and expected output
below comes from the timed rehearsal in
[evidence/demo_rehearsal.txt](evidence/demo_rehearsal.txt).

**Rules for honesty on stage**

- Say "historical" for the 4,000-question results and "live" only for things happening now.
- The A/B comparison makes two real model calls. Anything showing `cache_hit=True` is a
  replay of an earlier answer, and you must say so.
- The demo question comes from the 50-question development split, never from the experiment sample.

## Before the presentation (T-15 min, about 2 min of work)

Prerequisites: Docker Desktop running, Ollama installed with `qwen2.5:3b-instruct-q4_K_M`,
`uv sync --locked` done, and DVC data present (`dvc pull` if not).

```powershell
# Every terminal
$env:UV_CACHE_DIR = '..\.uv-cache'; $env:PYTHONPATH = 'src'
$env:HF_HUB_OFFLINE = '1'; $env:TRANSFORMERS_OFFLINE = '1'

# Terminal 1: containers (Qdrant data persists in the qdrant_storage volume)
docker compose up -d qdrant
$env:O2_GRAFANA_ADMIN_PASSWORD = [guid]::NewGuid().ToString('N')
docker compose -f compose.yaml -f compose.monitoring.yaml up -d --no-build --pull never prometheus grafana

# Terminal 2: metrics exporter (reads frozen results, probes live health; no model)
uv run --locked python scripts/monitor.py

# Terminal 3: demo router, real A/B code, separate demo database (ready in ~16 s)
uv run --locked python scripts/demo.py serve --fresh

# Terminal 4: MLflow UI
uv run --locked mlflow ui --backend-store-uri "sqlite:///$((Get-Location).Path.Replace('\','/'))/.mlflow/mlflow.db" --host 127.0.0.1 --port 5000

# Terminal 5 (presenter): load the model into memory without generating anything (~9 s)
Invoke-RestMethod http://127.0.0.1:11434/api/generate -Method Post -Body '{"model":"qwen2.5:3b-instruct-q4_K_M","keep_alive":"60m"}' | Out-Null
uv run --locked python scripts/demo.py health
```

Expected: seven `OK` lines and `All services healthy`. **Do not run `demo.py compare`
before the talk**, or the live comparison becomes a cache replay. If it was run by mistake,
restart Terminal 3 with `--fresh`.

**Browser tabs, in order**

1. https://github.com/younes285/MLPOS_O2
2. https://dagshub.com/younes285/MLPOS_O2
3. http://127.0.0.1:5000/#/experiments/5 (MLflow, O2_RAG_Final_AB_v2)
4. http://127.0.0.1:9090/targets
5. http://127.0.0.1:9090/graph?g0.expr=o2_historical_resolution_rate%7Bpopulation%3D%22all%22%7D&g0.tab=1
6. http://127.0.0.1:3000/d/o2-final (Grafana)
7. https://github.com/younes285/MLPOS_O2/actions
8. https://github.com/younes285/MLPOS_O2/blob/main/reports/final_decision.md

## Timeline

### 0:00–1:00 Repository and running infrastructure

Show tab 1 (README and folders `src/`, `scripts/`, `configs/`, `reports/`, `monitoring/`), then:

```powershell
docker ps --filter "name=rag-ab-testing-mlops" --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"
uv run --locked python scripts/demo.py health
```

Expected: qdrant, prometheus and grafana `Up`, all on `127.0.0.1` ports. Seven `OK` lines,
including `39449 points, green` and `digest matches frozen`.

> Say: "Qdrant, Prometheus and Grafana run in Docker Compose with digest-pinned images. The
> API and Ollama run on the host so the model can use the machine's memory directly. The
> health check also confirms that the model digest is the exact one we froze."

### 1:00–2:00 Data and reproducibility

```powershell
Get-Content artifacts\phase8_v2.dvc
uv run --locked dvc status
uv run --locked dvc status --cloud --remote dagshub
```

Expected: a pointer with `size: 573170954` and `nfiles: 6305`; `Data and pipelines are up
to date.` (2 s); `Cache and remote 'dagshub' are in sync.` (3 s). Then show tab 2.

> Say: "HotpotQA distractor validation, 4,200 questions in three disjoint splits, and one
> shared corpus of 39,369 paragraphs. Git stores only small pointer files; DVC stores
> 600 MB of data and results on DagsHub. That keeps Git light and every artifact
> hash-addressed. Fingerprints and the model digest are checked on every run."

### 2:00–4:00 Classic vs Agentic on the same question

```powershell
uv run --locked python scripts/demo.py compare
```

Expected (~8 s, **live inference**, identical to the recorded run because temperature is 0
and the seed is 42):

```
== A  Classic RAG  (router assigned demo-user-0; live inference)
answer: 'The Apple Dumpling Gang'   status: answered
retrieval calls: 1   LLM calls: 1   tokens: 1376   latency: ~1.5 s
== B  Agentic RAG  (router assigned demo-user-1; live inference)
answer: 'The Apple Dumpling Gang'   status: answered
retrieval calls: 2   LLM calls: 4   tokens: 5830   latency: ~2.6 s
  step 1: search query='Walt Disney films production order ...' -> 8 new docs
  step 2: search query='production order of The Apple Dumpling Gang ...' -> 3 new docs
  step 3: search ...  [rejected by guard: repeated_query]
  step 4: final_answer
```

> Say: "A does exactly one search and one generation from the top 8 documents. B gets a
> search tool: it wrote its own queries, searched twice, tried a repeated query that the
> budget guard rejected, then answered. Same answer, but 4× the tokens. That is the
> experiment's result in one question."

### 4:00–5:00 A/B router and sticky randomization

```powershell
uv run --locked python scripts/demo.py router
```

Expected (~1 s):

```
user=alice  -> variant A   cache_hit=True   latency 7 ms   (three times)
user=bob    -> variant B   cache_hit=True
Allocation of 10,000 synthetic user IDs (hash only, no requests): A=5073 B=4927
```

> Say: "The variant is sha256 of user ID plus a salt, so a user always gets the same
> variant with no session state. These answers are **cache replays**, in 7 ms with zero
> tokens, and the replay is never counted as a new observation. Over 10,000 IDs the hash
> gives about 50/50. The real experiment got 2,072 vs 1,928, and the sample-ratio check found
> no anomaly."

### 5:00–6:00 MLflow and results

Show tab 3, open run `final_v2_all` → Model metrics (`all.assigned` 4000, `all.error_rate` 0),
then:

```powershell
uv run --locked python scripts/demo.py results
```

Expected: the A/B table (41.70 vs 40.98 resolution; 1.410 vs 3.625 s p95; 1,400 vs 4,394 tokens).

> Say: "Every phase logged to MLflow with its parameters, metrics and frozen provenance,
> from development runs to the final A/B experiment. These are **historical** results from
> the completed 4,000-question run."

### 6:00–8:00 Prometheus and Grafana

Tab 4: target `o2` is **UP**. Tab 5: two series, `variant="A"` 0.417 and `variant="B"` 0.410.
Tab 6, the dashboard, from top to bottom:

- Assigned 2072 / 1928
- Resolution 41.7% / 41.0%
- Mean latency 1.10 s / 2.27 s
- p95 latency 1.41 s / 3.62 s (limit 5 s)
- Mean tokens 1400 / 4394 (limit 3000)
- Error rate 0% / 0%
- Live health: api, ollama and qdrant all `1`

> Say: "The six top panels are the frozen experiment, labelled 'Historical'. Only the bottom
> panel is live: it probes the API, Qdrant and Ollama every 15 seconds. The panel title
> still says 'API intentionally stopped' from the monitoring phase, but right now the
> demo router is running, so api shows 1. Replays never create new metrics."

Optional live proof: stop Terminal 3 (Ctrl+C), wait about 20 s, and api drops to 0. Restart it
afterwards without `--fresh`.

### 8:00–9:00 CI/CD and reliability

Tab 7 → latest run: four green jobs (lockfile and lint, unit and mocked integration tests,
Compose validation and container smoke test, secret scan).

> Say: "Every push runs four jobs. CI never downloads data or models and never calls an
> LLM, so it takes about a minute. Locally the full suite is 214 tests including real
> Qdrant and Ollama integration. A fresh clone reproduces all 6,528 historical artifact
> hashes. Phase 11 found and fixed a line-ending issue that broke that."

### 9:00–10:00 Decision and limitations

Tab 8.

> Say: "Classic resolved 41.70%, Agentic 40.98%: minus 0.72 points. Agentic p95 latency
> is 2.57× and tokens are 3.14×, above three of its five guardrails. The pre-set rule was:
> ship B only with a valid experiment, a significant improvement of at least 5 points and
> all guardrails passing. So we keep Classic RAG. Important: the first run aborted on memory
> after 70 questions, and the replication reused those questions under a capped runtime.
> The results are therefore descriptive. The planned tests, computed as exploratory
> numbers, show a 95% interval of −3.8 to +2.3 points, so even the optimistic end is below
> the 5 we needed, but we do not claim superiority or equivalence. The lesson: agentic
> complexity has to pay for its operational cost, and here it did not."

## Fallbacks

Each fallback uses recorded evidence. Say "recorded" out loud.

| Failure | Do this instead |
| --- | --- |
| Docker will not start | Show [grafana_dashboard.png](evidence/grafana_dashboard.png), [prometheus_targets.png](evidence/prometheus_targets.png), [prometheus_query.png](evidence/prometheus_query.png); run `demo.py results` (reads files only) |
| Ollama unavailable or inference slow (>30 s) | Ctrl+C, then `uv run --locked python scripts/demo.py compare --offline`: the recorded Phase 4 outputs for the same question, labelled "not live inference" |
| Qdrant connection failure | Same as above; `demo.py health` shows which service failed |
| Grafana unavailable | Prometheus tabs 4–5, or the screenshots |
| MLflow UI does not start | [mlflow_final_v2_all_run.png](evidence/mlflow_final_v2_all_run.png), [mlflow_final_ab_v2.png](evidence/mlflow_final_ab_v2.png) |
| No internet | Skip tabs 1, 2, 7 and 8: open [github_actions_run.png](evidence/github_actions_run.png) and the local `reports/final_decision.md`; skip `dvc status --cloud` and state the recorded result from `reports/phase8_versioning.json` |
| Router will not start | `demo.py router` needs it; instead say the rule and show `tests/test_serving.py::test_assignment_exact_and_distribution` passing: `uv run --locked pytest tests/test_serving.py -q --basetemp "$env:TEMP\o2-pytest"` (16 passed, ~3 s) |

## Shutdown (keeps all data)

```powershell
# Ctrl+C in Terminals 2, 3 and 4
docker compose -f compose.yaml -f compose.monitoring.yaml stop
```

Never use `down -v`: it deletes the Qdrant volume. The demo database `.serving/demo/` is
ignored by Git and separate from all experiment data.
