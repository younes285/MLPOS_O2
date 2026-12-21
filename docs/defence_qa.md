# Defence questions and answers

Each answer cites the implementation or the recorded evidence behind it.

**1. Why A/B testing instead of just an offline benchmark?**
Offline evaluation (Phases 4–5) compared both systems on the same 200 questions, but it
cannot show how a system behaves when it is served: randomized assignment, caching, latency
under a real router, and guardrails. The A/B test randomizes simulated users across the live
router and measures quality and operational cost together, with a decision rule fixed in
advance.

**2. Why HotpotQA?**
It is multi-hop: bridge questions need one fact to find the next, and comparison questions
need two entities. That is exactly where iterative agentic search should help, so it is a
fair test of B. The distractor setting adds realistic noise. Gold supporting facts let us
measure retrieval, not only answers. The license is CC BY-SA 4.0.

**3. Why Qwen2.5 3B (q4_K_M)?**
Both variants must run locally on one CPU machine with limited RAM, thousands of times. A
quantized 3B instruction model fits that budget and produces the structured JSON both
pipelines require. The same model, digest `357c53fb…`, temperature 0 and seed 42 is used for
both variants, so the model is held constant and only the architecture differs.

**4. Dense or hybrid retrieval?**
Measured on the 50 development questions only, at K=8: hybrid (BM25 + dense, RRF k=60) had
recall 0.89 and all-support hit 0.78, against dense's 0.87 and 0.74. The cost was about
300 ms more latency and a lower MRR (0.92 vs 0.97). We chose hybrid for complete
supporting-evidence coverage, which matters for multi-hop questions. Both variants share it
([phase2_retrieval.md](../reports/phase2_retrieval.md)).

**5. What exactly differs between Classic and Agentic RAG?**
A: one search for the question, the top 8 documents in rank order, one generation.
B: the model gets a `search` tool, writes its own queries, accumulates evidence and decides
when to answer. Same prompts format, corpus, retriever, citation validation and scoring.

**6. How is the agent kept under control?**
Hard limits: 3 searches, 4 LLM calls (the last reserved for the final answer), a 20,000-token
cumulative budget, 120 s per call and 300 s total. Repeated queries are rejected; the demo
shows one. Late results are discarded. The 4,000-question run had 0 budget violations, and
there are tests for each limit (`tests/test_agentic.py`).

**7. What is sticky randomization and why do we need it?**
`variant = sha256(user_id, salt)` (`src/rag_data/serving.py`). A user always sees the same
variant without any stored state, so there is no switching between systems for one user.
Every request is logged with its assignment. Repeats are served from the cache and never
counted as new observations.

**8. Why 2,072 vs 1,928 and not 2,000/2,000?**
The hash randomizes each user independently, so exact balance is not expected. A
sample-ratio-mismatch chi-square gives p = 0.023, above the pre-set α = 0.001, so there is
no evidence of an assignment bug. All estimates use the actual arm sizes. We did not rebalance,
because forcing 50/50 would break the randomization.

**9. How is a question "resolved"?**
Exact match = 1, or token F1 ≥ 0.8 against the gold answer. This rule was fixed in Phase 3,
before any A/B data, and is identical for both variants. Refusals, invalid outputs and errors
count as unresolved and stay in the denominator.

**10. How was the sample size chosen?**
Pilot baseline 38%. Detecting the pilot's 2.67 pp difference at 80% power would need
10,534 questions, more than the 4,000 available. With 4,000, power is 89.7% for the
pre-agreed practical effect of 5 pp, and the 80%-power minimum detectable effect is
4.34 pp ([phase6_experiment_design.md](../reports/phase6_experiment_design.md)).

**11. Is the result statistically significant?**
Not as a confirmatory claim. The pre-registered two-proportion z-test, computed as an
exploratory number, gives p = 0.64 with a 95% CI of −3.77 to +2.33 pp. Even the optimistic end
of that interval is below the +5 pp B needed. Latency and token differences are large and
precise (Welch: +1,168 ms and +2,995 tokens).

**12. Why only "exploratory"? What happened with the abort?**
The first run stopped after 70 questions because of a pre-set RAM safety rule. A fresh
4,000-question replication was approved, with new assignments and the 70 old results
excluded, but it reused those 70 questions and added a 512 MiB prompt-cache cap. The frozen
plan says that makes the evidence invalid for confirmatory inference, so we report it
honestly instead of presenting p-values as proof.

**13. What were the guardrails and what happened?**
For B: p95 ≤ 5 s, p95 ≤ 2× A, mean tokens ≤ 3,000, tokens ≤ 2× A, errors ≤ 1% (and ≤ 1 pp
above A). B exceeded the p95 ratio (2.57×), mean tokens (4,394) and the token ratio (3.14×).
Even the lower bootstrap bounds are over the limits. B stayed under 5 s p95 and had 0 errors.

**14. Why keep Classic RAG?**
The rule fixed in advance ships B only if the experiment is valid, the result significant,
the improvement ≥ 5 pp and all guardrails pass. None of these holds, and invalid or
inconclusive evidence falls back to the current system. Operationally, B costs 3× the
tokens for no measured gain.

**15. Why DVC and DagsHub instead of Git?**
The data and results come to about 600 MB in thousands of files. Git stores small
pointer files containing content hashes; DVC stores the content on DagsHub. Anyone can
`dvc pull` the exact bytes, and `dvc status --cloud` proves synchronization. It took 3 s in
the rehearsal.

**16. What does MLflow add?**
One place for every run's parameters, metrics and provenance: development runs, the pilot,
the design, and the final A/B (`O2_RAG_Final_AB_v2`, runs A, B and all, with 116 metrics).
It answers "which model, prompt and data produced this number", and the database snapshot
is versioned with DVC.

**17. How do Prometheus and Grafana fit in if the experiment is finished?**
An exporter publishes the frozen results with `variant` and `population` labels, plus live
health of the API, Qdrant and Ollama. Grafana shows them on one dashboard, titled so that
historical and live are not confused. Cache replays create no metrics, so they can never
look like new inference.

**18. Why Docker Compose and not Kubernetes?**
It is a single-machine project: Qdrant, Prometheus and Grafana with digest-pinned images,
named volumes, localhost-only ports and memory limits. The API and Ollama stay on the host to
use the machine's RAM directly. Kubernetes would add operational cost without a requirement.

**19. What does CI check, and what does it not?**
On every push there are four jobs: lockfile check and lint, unit and mocked integration tests
(the same selection gives 202 passed in a clean local clone), Compose validation with a
Qdrant container smoke test, and a gitleaks history scan.
CI deliberately does not download the dataset or model or call the LLM. Those real
integration tests run locally (214 tests in total).

**20. Could someone reproduce this?**
Yes: `uv sync --locked`, `dvc pull`, `docker compose up -d qdrant`, then pull the model with
the frozen digest. `scripts/verify_phase11.py` checks 6,528 artifact hashes, frozen sources,
dataset and embedding fingerprints, and the model digest. Phase 11 found that fresh clones
broke three frozen hashes because of line endings, and fixed it in `.gitattributes`. Results
are deterministic: the live demo reproduced the recorded tokens exactly.
