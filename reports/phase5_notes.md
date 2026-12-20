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
