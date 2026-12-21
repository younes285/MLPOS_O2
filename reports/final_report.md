# O2 final report: A/B testing Classic RAG vs Agentic RAG on HotpotQA

**Question.** Does an agentic RAG system (B), which can search several times before
answering, resolve more multi-hop questions than a classic single-retrieval RAG system (A),
at an acceptable operational cost?

**Answer.** Not in this experiment. Over 4,000 randomized questions, B resolved 40.98%
against A's 41.70%, while using 3.14× the tokens and 2.57× the p95 latency. Classic RAG stays
the default ([decision](final_decision.md)). The results are **descriptive only**, because
the original run aborted on memory (see [Limitations](#limitations)).

## 1. Architecture

Only implemented components are shown. The API, both RAG variants and the metrics exporter
run on the host; Qdrant, Prometheus and Grafana run in Docker Compose with digest-pinned
images; Ollama runs on the host.

```mermaid
flowchart LR
    client[Client / traffic simulator] -->|POST /questions| api
    subgraph api[FastAPI router - src/rag_data/serving.py]
        assign[Sticky assignment<br/>sha256 of user_id + salt] --> store[(SQLite store:<br/>requests, cache, exposures)]
    end
    assign -->|variant A| classic[Classic RAG<br/>1 retrieval + 1 generation]
    assign -->|variant B| agentic[Agentic RAG<br/>search tool, max 3 searches,<br/>4 LLM calls, 20k tokens, 300 s]
    classic --> retriever
    agentic --> retriever
    subgraph retriever[Shared hybrid retriever, K=8]
        dense[BGE-small dense] --> rrf[RRF fusion]
        bm25[BM25] --> rrf
    end
    dense <--> qdrant[(Qdrant 1.13.4<br/>39,449 vectors)]
    classic --> ollama[Ollama: qwen2.5 3B q4_K_M<br/>temperature 0, seed 42]
    agentic --> ollama
    eval[Evaluation scripts] --> mlflow[(MLflow, SQLite)]
    store -. results .-> eval
    exporter[Metrics exporter :9108<br/>frozen results + live health] --> prom[Prometheus :9090] --> grafana[Grafana :3000]
    exporter -. health probes .-> api & qdrant & ollama
```

```mermaid
flowchart LR
    raw[HotpotQA distractor<br/>validation] --> prep[Prepare: 4,200 questions<br/>dev 50, pilot 150, pool 4,000<br/>39,369-doc corpus]
    prep --> ret[Phase 2: retrieval eval<br/>on dev only]
    ret --> ab[Phases 3-4: A and B<br/>dev evaluation]
    ab --> pilot[Phase 5: paired pilot 150<br/>MLflow]
    pilot --> design[Phase 6: power analysis,<br/>frozen design and SAP]
    design --> run[Phase 8: 4,000 randomized<br/>questions, fresh run after abort]
    run --> analysis[Phases 9-10: descriptive<br/>analysis + monitoring]
    analysis --> decision[Decision: keep A]
    prep & ret & pilot & run -. versioned .-> dvc[(DVC remote:<br/>DagsHub)]
```

## 2. Data and retrieval

- **Dataset:** HotpotQA distractor validation (CC BY-SA 4.0), pinned revision, seed 42.
  4,200 questions are split into development (50), pilot (150) and experiment pool (4,000),
  keeping bridge/comparison proportions. One shared corpus of 39,369 deduplicated Wikipedia
  paragraphs, chunked into 39,449 vectors. Answers and labels are never retrievable. Details:
  README "Verified dataset statistics".
- **Retrieval (Phase 2, development only):** dense BGE-small, and hybrid dense + BM25 with
  reciprocal-rank fusion. Hybrid K=8 was selected: recall 0.89, MRR 0.92, all-support hit
  0.78. Both variants use the same retriever. [Report](phase2_retrieval.md).

## 3. The two variants

| | A: Classic RAG | B: Agentic RAG |
| --- | --- | --- |
| Retrieval | one search, top 8 | search tool, the model writes its own queries |
| LLM calls | 1 | up to 4 (last one reserved for the answer) |
| Budgets | 4,096 evidence tokens | 3 searches, 4 calls, 20,000 tokens, 300 s total |
| Same for both | model, prompt format, corpus, retriever, citation rules, scoring | |

[Classic report](phase3_classic_rag.md) · [Agentic report](phase4_agentic_rag.md)

## 4. Experiment design (frozen before data collection)

- **Unit:** one simulated user, one unique question. Assignment is
  `sha256(user_id, salt)`, which is sticky and stateless. Repeats are served from the cache
  and never count twice.
- **Primary metric:** resolution rate, where a question counts as resolved if EM = 1 or
  F1 ≥ 0.8.
- **Sample size:** the pilot baseline was 38%. 4,000 questions give 89.7% power for a 5 pp
  difference, and the 80%-power minimum detectable effect is 4.34 pp
  ([power analysis](phase6_experiment_design.md)).
- **Guardrails for B:** p95 latency ≤ 5 s, and ≤ 2× A's; mean tokens ≤ 3,000, and ≤ 2× A's;
  operational errors ≤ 1%.
- **Ship rule:** valid experiment, p < 0.05, a positive CI lower bound, ≥ 5 pp improvement
  and all guardrails passing. Otherwise keep A.
- **Plan:** [statistical analysis plan](phase6_statistical_analysis_plan.json).

## 5. Results (historical, 4,000 questions)

| Metric | A: Classic | B: Agentic |
| --- | ---: | ---: |
| Questions | 2,072 | 1,928 |
| Resolution rate | 41.70% | 40.98% |
| Exact match | 37.84% | 37.29% |
| Mean F1 | 0.4838 | 0.4805 |
| Mean / p95 latency | 1.098 s / 1.410 s | 2.267 s / 3.625 s |
| Mean tokens | 1,399.71 | 4,394.46 |
| Errors / timeouts | 0 / 0 | 0 / 0 |

The run took 2 h 7 min and used 11.37 M tokens, with no lost, duplicated or cached primary
observations ([experiment report](phase8_ab_experiment.md)). Exploratory pre-registered tests
and guardrail intervals are in [final_decision.md](final_decision.md).

## 6. MLOps

| Concern | Implementation | Evidence |
| --- | --- | --- |
| Data and artifact versioning | DVC with a DagsHub remote; Git holds only pointers | `reports/phase8_versioning.json` (cloud status in sync, 6,528 files) |
| Experiment tracking | MLflow (SQLite), experiments O2_RAG_Development → O2_RAG_Final_AB_v2 | [screenshot](../docs/evidence/mlflow_final_v2_all_run.png) |
| Serving | FastAPI router, sticky assignment, persistent answer cache | [Phase 7 report](phase7_serving.md) |
| Monitoring | Prometheus + one Grafana dashboard; historical and live metrics kept separate | [dashboard](../docs/evidence/grafana_dashboard.png) |
| CI/CD | GitHub Actions: lockfile and lint, tests, Compose and container smoke test, secret scan | [run](https://github.com/younes285/MLPOS_O2/actions/runs/50700332405), [screenshot](../docs/evidence/github_actions_run.png) |
| Reproducibility | uv lockfile, pinned model digest, prompts, seeds, frozen-hash checks | [Phase 11 report](phase11_verification.md) |

## Limitations

1. **Descriptive only.** The first run aborted after 70 questions because RAM ran out. The
   approved replication reused those 70 questions and ran with a 512 MiB prompt-cache cap,
   so the frozen plan forbids confirmatory claims. The pre-registered tests are reported as
   exploratory numbers only.
2. Satisfaction is a correctness proxy (EM/F1), not human feedback. Users are simulated,
   with one question each.
3. Everything ran on one CPU machine with one 3B model, so absolute latency and quality do
   not generalize.
4. The official assignment PDF was not available when the compliance checklist was written
   ([compliance](../docs/requirements_compliance.md)).

## Reproduce and demo

README sections "CI/CD, reproducibility and operations" and "Reproduce Phase 1";
[demo runbook](../docs/demo_runbook.md); [defence Q&A](../docs/defence_qa.md).
