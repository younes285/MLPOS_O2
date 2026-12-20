# Phase 5: Offline pilot evaluation and MLflow tracking

## Frozen pipelines and protocol

Freeze `0f0809f55acc0a091f5f05fc91dee9e66135fd9a7c94de12f5ce959987b2221c`; pipeline version `457b5abd1355542e5f61f8fb7039d6b6ea2c561bd2906f4b479f519e213248b9`.
Approved pipeline Git commit: `22f4e4e1b4014b1ac0d19a16ccd46cd1ec32568b`. The evaluator working tree was
recorded dirty=True before its publication; exact evaluator sources and
dependency-lock hashes are included in the immutable freeze, rather than pretending they were in the base commit.

Classic RAG and Agentic RAG reuse the approved Phase 4 sources without architecture, prompt, retrieval,
normalization or threshold changes. No training, model registration or pilot-driven tuning was performed.

| Setting | Frozen value |
| --- | --- |
| Dataset fingerprint | `5fcc49d07a213596f311580941b2ade0889c1af7ac9e641be2ec695bad9f3843` |
| Pilot SHA-256 | `dd7d3117dfe5283d682e66cab09df92f07de9030e9b050111ba716de81fafc5a` |
| Model / quantization | qwen2.5:3b-instruct-q4_K_M / Q4_K_M |
| Model digest | `357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b` |
| Runtime | ollama 0.40.25 |
| Retriever | hybrid, K=8 |
| Embedding revision | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` |
| Context / evidence / output budget | 8192 / 4096 / 256 tokens |
| Agent limits | `{"cumulative_token_budget": 20000, "llm_call_timeout_seconds": 120, "max_llm_calls": 4, "max_query_characters": 300, "max_search_calls": 3, "search_call_timeout_seconds": 120, "total_timeout_seconds": 300}` |
| Seed / temperature | 42 / 0 |

Prompt versions, both prompt hashes, complete configurations, model details, hardware and runtime
are in `reports/phase5_frozen_configurations.json` and the DVC freeze file.

Exactly 150 existing pilot questions (120 bridge, 30 comparison) were evaluated with both variants.
Questions retain the original split order; pairs run sequentially AB, BA, AB, BA. Both variants receive
three warmups on the same hand-written question. Gold answers/types/support annotations reach only
the offline scorer, never either inference pipeline. The 4,000 candidate questions were not loaded.
Integrity checks preserve their recorded fingerprint through existing DVC metadata; the new pilot
evaluator does not open that file. Existing full-suite integrity tests only hash dataset bytes.

Resolution remains `EM == 1 or F1 >= 0.8`. Every failure, refusal and invalid output stays unresolved
in the denominator. Incremental results include full freeze provenance, fsync after each response and
strict resume validation; completed valid or failed responses are never rerun merely for their outcome.

## Actual pilot results

| Metric | A all | B all | A bridge | B bridge | A comparison | B comparison |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| N | 150 | 150 | 120 | 120 | 30 | 30 |
| Exact Match | 0.3533 | 0.3867 | 0.3083 | 0.325 | 0.5333 | 0.6333 |
| Mean F1 | 0.4739 | 0.452 | 0.4512 | 0.4011 | 0.5651 | 0.6556 |
| Resolution rate | 0.38 | 0.4067 | 0.3417 | 0.35 | 0.5333 | 0.6333 |
| Refusal rate | 0.0667 | 0.0067 | 0.0583 | 0 | 0.1 | 0.0333 |
| Invalid output rate | 0 | 0.0067 | 0 | 0 | 0 | 0.0333 |
| Error rate | 0 | 0.0067 | 0 | 0.0083 | 0 | 0 |
| Citation validity | 1 | 0.9932 | 1 | 1 | 1 | 0.9655 |
| Supporting-document coverage | 0.8733 | 0.85 | 0.8458 | 0.8167 | 0.9833 | 0.9833 |
| All supporting documents hit | 0.7533 | 0.7067 | 0.7 | 0.6417 | 0.9667 | 0.9667 |
| Final-context supporting coverage | 0.8733 | 0.85 | 0.8458 | 0.8167 | 0.9833 | 0.9833 |
| Latency mean ms | 1332.3934 | 3146.1119 | 1395.5321 | 3217.0163 | 1079.8385 | 2862.4944 |
| Latency median ms | 1084.9166 | 2260.2657 | 1117.6106 | 2143.6091 | 972.5554 | 2417.9805 |
| Latency p95 ms | 2572.6436 | 7045.8692 | 3334.2554 | 7961.8399 | 2104.0014 | 4266.9998 |
| Mean input tokens | 1414.7133 | 4228.62 | 1455.7917 | 4261.8583 | 1250.4 | 4095.6667 |
| Mean output tokens | 26.5867 | 82.48 | 26.7417 | 82.9 | 25.9667 | 80.8 |
| Mean total tokens | 1441.3 | 4311.1 | 1482.5333 | 4344.7583 | 1276.3667 | 4176.4667 |
| Mean retrieval calls | 1 | 1.5733 | 1 | 1.5333 | 1 | 1.7333 |
| Mean LLM calls | 1 | 3.2867 | 1 | 3.2583 | 1 | 3.4 |

Citation validity checks IDs against visible evidence, not semantic entailment or factual grounding.

## Resource efficiency and descriptive differences

| Measure | A | B |
| --- | ---: | ---: |
| resolved | 57 | 61 |
| total tokens | 216195 | 646665 |
| total seconds | 199.859 | 471.9168 |
| tokens per resolved | 3792.8947 | 10601.0656 |
| seconds per resolved | 3.5063 | 7.7363 |
| Requests with fully reported tokens | 150 | 149 |

Token sums are observed/model-reported consumption. If a backend failure has partial telemetry,
its missing tokens are not invented: that variant's total and token-based efficiency/incremental
ratios are lower bounds. Conservative controller budget charges are separate admission accounting,
not measured consumption. Completeness is recorded in `reports/phase5_telemetry.json`.

| B minus A | all | bridge | comparison |
| --- | ---: | ---: | ---: |
| additional resolved | 4 | 1 | 3 |
| additional total tokens | 430470 | 343467 | 87003 |
| additional tokens per additional resolved | 107617.5 | 343467 | 29001 |
| resolution difference pp | 2.6667 | 0.8333 | 10 |
| mean latency difference ms | 1813.7185 | 1821.4842 | 1782.656 |
| mean tokens difference | 2869.8 | 2862.225 | 2900.1 |

Incremental tokens per additional resolution are defined only for a positive difference in resolved
questions. A missing value means this denominator is not positive. Tokens and runtime are measured
resource proxies; there is no invented monetary API cost. Total time sums request durations and excludes setup.

## Agent evaluation

| Metric | all | bridge | comparison |
| --- | ---: | ---: | ---: |
| successful tool call rate | 1 | 1 | 1 |
| repeated query rate | 0.3099 | 0.321 | 0.2676 |
| invalid action rate | 0.2191 | 0.2225 | 0.2059 |
| search limit hit rate | 0.1267 | 0.1 | 0.2333 |
| llm call limit hit rate | 0.4533 | 0.4333 | 0.5333 |
| timeout count | 0 | 0 | 0 |
| token budget violation count | 0 | 0 | 0 |
| mean agent steps | 3.2867 | 3.2583 | 3.4 |

| Termination reason | count |
| --- | ---: |
| final_answer | 147 |
| insufficient_evidence | 1 |
| llm_call_limit | 1 |
| llm_error | 1 |

Repeated proposals consume LLM budget but are not executed again. Invalid-action rate includes
rejected repetitions; it is distinct from the invalid-final-output rate. Limit flags include successful
answers on the final allowed call and therefore do not imply failure.

## Paired outcomes and error analysis

| Outcome | all | bridge | comparison |
| --- | ---: | ---: | ---: |
| both succeed | 47 | 33 | 14 |
| a fails b succeeds | 14 | 9 | 5 |
| a succeeds b fails | 10 | 8 | 2 |
| both fail | 79 | 70 | 9 |

| Failure attribution | A | B |
| --- | ---: | ---: |
| success | 57 | 61 |
| retrieval_failure | 33 | 37 |
| context_construction_failure | 0 | 0 |
| generation_failure | 60 | 50 |
| operational_failure | 0 | 2 |

| Evidence recovery measure | count |
| --- | ---: |
| a missing evidence | 37 |
| b recovered evidence | 6 |
| b recovered and resolved | 2 |
| b lost evidence a had | 13 |
| b multi search questions | 67 |
| b extra search added required document | 8 |
| b extra search added and resolved | 2 |
| Later B searches recovered full support missing after its first search | 8 |

These descriptive overlaps do not establish that additional search caused an improvement.

## Representative observable trajectories

**both succeed** (`5a711ef85542994082a3e5ac`): Which hospital, the Psychiatric Institute of Washington or Howard University Hospital, is known for serving the African American community including former slaves?

Gold: Howard University Hospital. A: Howard University Hospital; B: Howard University Hospital. Attribution B: success.

- Step 1: search; Psychiatric Institute of Washington Howard University Hospital African American community former slaves; executed; ; new documents 8.
- Step 2: search; Psychiatric Institute of Washington Howard University Hospital African American community former slaves; rejected; repeated_query; new documents 0.
- Step 3: final_answer; ; accepted; ; new documents 0.

**a fails b succeeds** (`5a72aec45542994cef4bc3d7`): Which author lived longer, Nelson Algren or Nathanael West?

Gold: Nelson Algren. A: Nathanael West; B: Nelson Algren. Attribution B: success.

- Step 1: search; Nelson Algren Nathanael West lifespan; executed; ; new documents 8.
- Step 2: search; Nelson Algren Nathanael West lifespan comparison; executed; ; new documents 0.
- Step 3: search; Nelson Algren Nathanael West lifespan comparison; rejected; repeated_query; new documents 0.
- Step 4: final_answer; ; accepted; ; new documents 0.

**a succeeds b fails** (`5a72df8d5542992359bc31b4`): What East of Piccadilly star apperared in dozens of stage performances?

Gold: Sebastian Lewis Shaw. A: Sebastian Shaw; B: Judy Campbell. Attribution B: retrieval_failure.

- Step 1: search; East of Piccadilly star appeared in dozens of stage performances; executed; ; new documents 8.
- Step 2: search; East of Piccadilly star appeared in dozens of stage performances; rejected; repeated_query; new documents 0.
- Step 3: final_answer; ; accepted; ; new documents 0.

**both fail** (`5a72339855429971e9dc934d`): Which song reached number 3 on the "Billboard" Hot 100 that featured guest vocals fron Allessia Cara And Khalid?

Gold: 1-800-273-8255. A: "Stay"; B: What's It Gonna Be?!. Attribution B: generation_failure.

- Step 1: search; song reached number 3 on Billboard Hot 100 featuring Allessia Cara and Khalid; executed; ; new documents 8.
- Step 2: final_answer; ; accepted; ; new documents 0.

**unsuccessful bridge with repeated query** (`5a72df8d5542992359bc31b4`): What East of Piccadilly star apperared in dozens of stage performances?

Gold: Sebastian Lewis Shaw. A: Sebastian Shaw; B: Judy Campbell. Attribution B: retrieval_failure.

- Step 1: search; East of Piccadilly star appeared in dozens of stage performances; executed; ; new documents 8.
- Step 2: search; East of Piccadilly star appeared in dozens of stage performances; rejected; repeated_query; new documents 0.
- Step 3: final_answer; ; accepted; ; new documents 0.

**unsuccessful bridge with repeated query** (`5a769b115542993569682c51`): What American bluegrass singer performed the song Restless with The New Nashville Cats?

Gold: Mark O'Connor. A: Mark O'Connor; B: Carl Perkins. Attribution B: retrieval_failure.

- Step 1: search; American bluegrass singer performed the song Restless with The New Nashville Cats; executed; ; new documents 8.
- Step 2: search; American bluegrass singer performed the song Restless with The New Nashville Cats; rejected; repeated_query; new documents 0.
- Step 3: final_answer; ; accepted; ; new documents 0.

## MLflow tracking and preservation

Persistent local SQLite database `.mlflow/mlflow.db`, local artifact directory `.mlflow/artifacts`.
MLflow 3.7.0 is locked with SQLAlchemy 2.0 (<2.1): the initially resolved SQLAlchemy 2.1 removed an API
required by MLflow, detected by the real SQLite test and corrected before pipeline freezing or pilot access.
MLflow installation also constrained PyArrow to 22.0.0. All pinned inference package versions are unchanged;
the full suite was rerun after installation. No model training/registration or network tracking service.

| Experiment | Variant | Run ID |
| --- | --- | --- |
| O2_RAG_Pilot | A | `2417008ca10449759944f409d61eaf3e` |
| O2_RAG_Pilot | B | `474f5e61afed49adab5eb586c0a5282f` |
| O2_RAG_Development | A | `badd60d78c5f4ff18c15cc0dc7cc2b1f` |
| O2_RAG_Development | A | `ad2f75e985d64a8eb3901a5695d24689` |
| O2_RAG_Development | B | `9a8c7e8281cb46acab9a4d2eb6485e3a` |
| O2_RAG_Development | A | `ab275c012a7a4411a055a4cdcea96ea2` |
| O2_RAG_Development | B | `d349374ead84446d9837ee3a98e9b131` |
| O2_RAG_Development | A | `8fb15b469444409d9a8efc3f9f8a0873` |
| O2_RAG_Development | B | `d91ea6e5b0564748b0b00ccbb86b25cd` |
| O2_RAG_Development | retrieval | `750795faeb394fb4b6506117afdc6a89` |

Start the local UI with the README command, then use the experiment/run identifiers above.
Eight historical retrieval/development runs are imported into `O2_RAG_Development`, including both
pre-correction agent runs. They are explicitly historical and never mixed with `O2_RAG_Pilot`.
Predictions, final trajectories, metrics, frozen parameters and reports are logged as artifacts.
Versioned machine-readable results and a consistent SQLite/artifact snapshot live in DVC under
`artifacts/phase5`; large databases and generated outputs are excluded from Git. Restored SQLite
artifact paths refer to the original workspace; use `log-results` to import versioned pilot artifacts
into a fresh local store on another path, without inference. `import-development` restores history.

## Smoke, tests and limitations

Saved paired smoke estimate: 401.40 s for 150 questions per variant. Measured paired request time: 671.78 s.
Full tests: 140 passed, no failures/errors/skips; includes real Qdrant/Ollama
and real SQLite MLflow write/readback. Metrics, matching IDs, order, freeze hashes, preserved development
artifacts and all 150 standalone B trajectories were independently verified.

Strict HotpotQA EM/F1 penalizes aliases, partial answers and some plausible synonymous phrases. Gold
answers were not edited; representative questionable/partial outcomes must be read in that light.
A valid citation ID does not prove factual support. The global corpus is transductive as defined in Phase 1.
Single-host background load, limited RAM and native scheduling affect latency. Temperature zero and a
fixed seed do not guarantee identical GPU output. Timed-out native/server work may finish later, but
cannot mutate the finished request/evidence. Unknown failed-call tokens are partial, not fabricated.

Optional consistency study skipped: Optional repeated development inference omitted to bound local GPU/runtime use; existing development repeats are historical and are not independent pilot observations.

## Inputs for Phase 6, without power analysis

Baseline resolution 0.380000; challenger 0.406667; observed difference 2.6667 percentage points.
Full per-question latency/token distributions, percentiles and type-specific effects are saved as
`phase6_inputs.json` in the pilot artifact directory. Use these as descriptive inputs for later sample
size and guardrail work. No final power analysis, randomized traffic, hypothesis test or shipping decision.

Setup references: [MLflow SQLite tracking](https://mlflow.org/docs/latest/tracking/tutorials/local-database/),
[MLflow artifact stores](https://mlflow.org/docs/latest/tracking/artifact-stores/).

## Pilot findings and recorded exceptions

- A resolves 57/150 (38%); B 61/150 (40.6667%), a net four questions or 2.6667
  percentage points. B has higher EM (58 versus 53 exact answers), but lower mean
  F1 (0.452016 versus 0.473941). This is mixed descriptive evidence, not established
  superiority. No threshold, prompt, model or retrieval setting was tuned.
- Bridge resolution is 41/120 for A versus 42/120 for B (+0.8333 percentage points).
  Comparison resolution is 16/30 versus 19/30 (+10 percentage points). Bridge F1
  decreases from 0.451156 to 0.401131; comparison F1 increases from 0.565079 to
  0.655556. Overall means should not hide these different trade-offs.
- Both resolve 47 questions, A alone 10, B alone 14, neither 79. A's 93 unresolved
  cases comprise 33 retrieval and 60 generation failures. B's 89 comprise 37
  retrieval, 50 generation and two operational/validation failures. Neither has
  a measured context-construction failure.
- B searches more than once on 67 questions. Later searches add a required document
  on eight and recover full support missing after its first search on eight; two
  of the eight questions resolve. B recovers full evidence A missed on six questions
  (two resolve), but loses full evidence on 13 questions where A had it. Overall
  supporting-document coverage drops from 87.3333% to 85%; all-support hit rate from
  75.3333% to 70.6667%. Extra search does not imply better overall retrieval.
- All 236 executed search calls succeed. There are 106 rejected repeated-query
  proposals and two unsupported final-answer proposals without citations. These
  108 rejected actions are charged in the 493 LLM calls. Repeated-query rate is
  30.9942% of 342 search proposals; invalid-action rate 21.9067% of 493 LLM calls.
  B reaches the search limit on 19 requests and LLM limit on 68, including successful
  final-call answers. There are zero request timeouts or token-budget violations.
- **All measured operational/validation exceptions are retained:** B question
  `5a81f10055429903bc27ba06` terminates `llm_call_limit` with
  `unsupported_answer_without_citations`; B question `5ac3e01d5542997ea680c969`
  terminates `llm_error` after Ollama returns HTTP 500. Both are unresolved and
  were not retried. B also has one refusal; A has ten refusals and no operational
  or invalid-output errors. B termination counts: 147 final answers, one insufficient
  evidence, one LLM-call limit, one LLM error.
- The HTTP 500 request has partial telemetry: 4,197 observed tokens and 7,851 budget
  charges. B has complete model counts for 149/150 requests. Its 646,665 observed
  total tokens, 4,311.10 per question and 10,601.07 per resolved question are lower
  bounds; A's fully reported values are 216,195, 1,441.30 and 3,792.89. B's 650,319
  conservative budget charges are not measured consumption. See `phase5_telemetry.json`.
  Relative to four net additional resolutions, the observed additional 430,470
  tokens imply at least 107,617.5 additional tokens per net extra resolved question.
- Measured pipeline time sums to 199.86 s for A and 471.92 s for B, or 3.51 versus
  7.74 s per resolved question. Mean latency is 1.332 versus 3.146 s; p95 2.573
  versus 7.046 s. The saved smoke estimate was 401.40 s for the paired pass;
  measured request durations total 671.78 s. The one uninterrupted evaluator session
  records 01:53:28 to 02:05:06 UTC; this wall interval also includes warmups and
  non-request overhead. The tool connection reset, but the same process continued
  to completion; zero results were resumed or repeated.
- RAM availability at the recorded session boundaries was 1.89/1.71 GiB. Background
  load and tool/host timing variability limit latency precision; outliers remain.
  The session, warmups, smoke and raw timestamps are preserved. No causal attribution
  of the HTTP 500 or latency variation to the connection reset is asserted.
- Strict scoring examples requiring human interpretation, without changing gold:
  on `5a834ed95542990548d0b1ca`, B returns `712 Fifth Avenue` against gold
  `712 5th Avenue`, F1 0.6667, unresolved. On `5a7a3edd5542990783324ed9`, A returns
  `Cheviot Beach near Portsea, Victoria` against `Portsea, Victoria`, F1 0.5714,
  unresolved. Such alias/granularity cases illustrate the fixed metric's limits;
  they are not automatically relabeled as correct and no gold answer is edited.

## Preparation issues and reproducibility

The initial full-suite attempt had 133 passing tests, four failures and two setup
errors because the Docker/Qdrant service was unresponsive. With explicit user
approval, Docker Desktop was restarted while preserving its volumes. The same
collection returned with 39,449 vectors; no indexing, data preparation or embedding
generation ran. All 139 tests then passed. Before any pilot inference, the new freeze
verifier found a CRLF/LF mismatch in an otherwise unchanged approved config; canonical
Git text comparison and an additional regression fixed that verification issue.
Final full validation passed **140 tests**, zero failures/errors/skips, in 44.73 s.
Both earlier XML records are preserved, separately from final test and pilot evidence.

The freeze's raw hashes remain strict about exact checkout bytes, dependency/runtime
versions and hardware. Equivalent line-ending changes can therefore require a new
resume identity, even though approval checks compare Git-normalized text. Existing
versioned results can be inspected/re-logged without inference on another machine.
No RAG pipeline defect or configuration change was introduced during this phase.
The final candidate question file is not opened by the new evaluator; existing
full-suite preservation tests hash it without parsing questions. DVC preserves its
approved data version. All prior development measurements remain separate and intact.
