# Phase 7: serving, sticky assignment and persistent answers

The existing Classic RAG and Agentic RAG run behind one loopback FastAPI API.
Neither pipeline, prompt, retriever, model, scoring rule nor execution budget changed.
The earlier user request authorized Phases 7 and 8 with the published Phase 6 design unchanged;
`configs/phase78_authorization.json` binds this authorization to the exact design SHA.
The historical Phase 6 proposal and its old approval flags remain unchanged.
The latest user instruction supersedes the earlier execution scope: **finish Phase 7
only and stop**. Phase 8 is paused; no final candidate content has been opened or run.

## API and operation

From the project root in PowerShell:

```powershell
$env:PYTHONPATH = 'src'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
uv run --locked python scripts/serve.py
```

The single process listens on `127.0.0.1:8000`. `GET /health` reports process health;
`GET /ready` verifies SQLite, exact Ollama model digest and populated Qdrant collection;
`GET /experiment` exposes frozen provenance and assignment version. `GET /docs` provides
the validated schema. This is a local experiment service, with no public deployment.

```powershell
$body = @{request_id='demo-1'; user_id='demo-user'; question_id='handwritten-jaws'; question='Who directed the film Jaws?'} | ConvertTo-Json
Invoke-RestMethod http://127.0.0.1:8000/questions -Method Post -ContentType application/json -Body $body
```

Only the four request fields are accepted. Answers, question types, supporting facts
and variant overrides are rejected. Serving never loads the evaluation question splits.
The adapter calls the original A/B implementations directly; evaluation is separate.

Assignment is `sha256_u64_v1`, exactly Phase 6: SHA-256 of UTF-8
`experiment_id|assignment_salt|user_id`, first eight bytes unsigned big endian,
A below 2^63, otherwise B. No rebalancing, process-dependent hashes or labels are used.

## SQLite schema and failure semantics

The ignored `.serving/requests.sqlite3` uses WAL and FULL durability with short
transactions. A process lease prevents simultaneous owners and unsafe recovery.
`requests` stores the immutable request body, assignment, provenance, eligibility,
assignment/completion timestamps and checked original result. Assignment commits before
inference. `cache` stores immutable original results and checksums, including trajectories.
`deliveries` appends actual delivery metrics separately. `manifest` registers final
primary request/user/question identities with uniqueness constraints before final traffic;
`metadata` binds its hash for compatible resume. No ground truth enters these tables.

The cache key includes variant, question ID, exact UTF-8 question-content hash,
pipeline/model/dataset fingerprints, serving source/config fingerprints and cache schema.
Checksums and response schemas are validated before reuse. A/B and incompatible
configurations cannot share results. Completed failures are also immutable tombstones.

`original` retains the inference latency, tokens, calls, timestamp, status, evidence and
trajectory. Top-level latency measures this delivery. On cache hits all top-level
token/call counters are zero; original counters are retained. Same request/body is a
duplicate delivery, not a new observation. Conflicting bodies or in-flight duplicates
return 409. Invalid request schemas return 422; readiness/integrity errors return 503.

One inference runs at a time. The outer 300-second deadline rejects late answers without
changing A's internal behavior or B's existing limits. A timed-out worker only owns a
private result queue and cannot publish late evidence or mutate SQLite. The service
quarantines new inference after an outer timeout because backend compute cannot be
forcibly cancelled; verify the backend is idle before restarting. Unknown costs remain
null, not fabricated zero. Restart marks assigned-but-uncompleted requests interrupted
and unresolved, preserving a failure tombstone. There are no model inference retries.

## Validation evidence

All **178 tests passed**, zero failures/errors/skips, including existing real Qdrant and
Ollama integrations and 16 new serving cases. The final full run took 60.58 seconds.
The earlier 173-test run also passed, but spans a long host scheduling gap; its duration
is not an inference-runtime measurement. Warnings: Starlette deprecates its httpx adapter;
the existing in-memory Qdrant fixture warns that payload indexes have no effect locally.

`reports/phase7_smoke.json` records six real original API calls, three per variant, using
only the handwritten Jaws question. Both variants answered. Six immediate replays and
one post-restart replay preserved original results with zero new tokens/searches/model
calls. Original A latencies were 8513.01, 636.69 and 593.79 ms; B latencies were 1802.05,
2733.28 and 1113.62 ms. The first A call includes model warmup; this tiny smoke is not a
quality or performance comparison. Use the unchanged pilot distribution for final runtime
planning: 4000 total, about 2.49 hours, at least 11.50 million tokens; 1.5x runtime 3.73h.

Fingerprints of corpus, embeddings, manifest, development/pilot, 14 pipeline sources,
model digest and inference dependencies match the freeze. Phase 7 did not open final
candidate content. Existing DVC targets and DagsHub were synchronized before publication.
Full smoke responses, SQLite snapshot and final test XML are versioned via phase7.dvc.
Machine acceptance evidence is `reports/phase7_validation.json`.

## Phase 8 checkpoint

For a future Phase 8, only after a new user instruction: freeze 4000 unique questions (3196 bridge, 804
comparison), seed42 shuffle, one synthetic user/primary request per question and exact
50/50 sticky assignment. Run only each assigned pipeline sequentially; persist every
completion, preserve failures and forbid incompatible resume. Replay separately after
primary completion. No final outcome tests or deployment decision belong to Phases 7/8.
