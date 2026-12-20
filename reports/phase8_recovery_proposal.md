# Phase 8 RAM investigation and proposed recovery protocol

Status: **proposal only; no new experiment or inference was launched**. The aborted
version 1 remains aborted. This document does not amend its frozen files retroactively.

## 1. Preserved evidence

All 219 files in the existing 41,643,125-byte Phase 8 DVC payload match their recorded
SHA-256 values. Its existing DVC pointer and original abort record are unchanged.
A separate local archive contains those files, execution/evaluator sources, relevant
runtime logs and preservation manifests. Archive CRC and every entry's SHA-256 passed.

- Archive: `artifacts/phase8_recovery_review/aborted_run_evidence.zip`.
- Archive SHA-256: `91dc98702978f870fac1f3f18096f7511ab612cd5a8681ea73931fc01f112f8c`.
- Preservation proof: `reports/phase8_recovery_preservation.json`.
- Original experiment manifest: `f0d104213912ec397f91339ee931c14bc55263a5de0bca34eef163b938177554`.
- Original Git base: `dad61673d4508436b7c95630687fa8a5305b238f`.

The SQLite backup passes integrity checks: 70 primary assignments, 70 completed
results, no in-flight requests or lost completed results, and 3930 unexposed questions.
Original predictions, scores, trajectories, cache entries, test XML and three KILLED
MLflow runs remain preserved. Prior 11 MLflow runs and earlier project artifacts remain
intact. Preservation is local; this review does not claim a new DagsHub upload or GitHub
publication. The previous complete test run was 196 passes, zero failures/errors/skips;
this investigation uses read-only diagnostics and preservation checks, not new inference.

## 2. Exact stop mechanism versus underlying allocation cause

### Established facts

The runner raised `RuntimeError: approved_resource_abort` at
**2026-12-20 14:38:59.676200 UTC / 16:38:59.676200 Beirut**, after 70 completed requests,
119.241 seconds after the first primary assignment. The exact path is:

1. `psutil.virtual_memory().available` measured host available physical memory.
2. At request boundaries, `low_since` was retained while samples stayed below 512 MiB
   and reset at a sample at or above that threshold.
3. `operational_abort(...)` returned the resource-stop reason when elapsed low-memory
   time reached 60 seconds, or disk was below 2 GiB.
4. The controller persisted `abort.json` before raising the explicit exception.

At the stop, RAM was **441,839,616 bytes / 421.371 MiB**, below the 536,870,912-byte
threshold. Disk remained **28,931,477,504 bytes / 26.945 GiB**; disk did not trigger it.
Session-start available RAM was 2,639,708,160 bytes / 2517.422 MiB. Preflight after
model load had shown 2,528,538,624 bytes. GPU usage was 2447/6144 MiB at that preflight.

This was an intentional resource-safety exception, not a model token-budget violation,
HTTP failure, data-corruption event, lost-response incident, or observed GPU OOM.
All 70 requests had completed; the resource decision occurred before dispatching the next.
There were no request-level operational errors, timeouts or budget violations in this prefix.

Windows event queries for the 16:30–16:45 local window found no matching resource-exhaustion
event 2004, display reset 4101 or application crash 1000. The retained Ollama log window
contains no OOM keyword and includes a pre-run system-memory report of 15.4 GiB total,
2.7 GiB free and 3.3 GiB free swap. These are corroborating observations, not proof that
every possible OS-level issue has been excluded.

### What cannot be established retrospectively

The exact allocating process, allocation stack and whether there was a memory leak
**cannot be proven from the saved run telemetry**. It logged no continuous per-process
RSS/private-commit trace, and the first 100-question resource checkpoint was never reached.
The duration condition is supported by the frozen controller path; a continuous 60-second
low-memory trace was not saved. Boundary samples do not prove memory was below threshold
at every instant between samples. There is no independent saved timestamp for the first
low sample. A sleep/telemetry-gap detector was also absent.

Session diagnostics near the stop observed substantial host memory pressure: about
6.88 GiB in Windows Memory Compression, an Ollama-owned llama-server with approximately
7.95 GiB private commit, the API Python process near 1.93 GiB private commit, and two VMs
with substantial committed memory. **Private commit is not resident RAM**, and these
figures cannot be summed with compression to attribute physical-memory consumption.
Those process observations were recorded in the working session rather than a continuous
archived profiler trace. They support combined host pressure as a plausible explanation;
they do not establish an Ollama leak or identify a particular unrelated application as
the cause. No unsupported claim about an 8 GiB prompt cache is made.

After applications were closed, available RAM was 4,871,393,280 bytes. Subsequent passive
samples were approximately 4.12–4.13 GB, without new inference. The current backend PID
differs from the stop-time PID, so app closure and backend lifecycle effects cannot be
separated retrospectively. Current numeric backend flags show context 8192, parallelism
1 and batch/microbatch 512; they do not document the old process's allocation history.

**Conclusion:** exact software trigger proven; recoverable host-memory pressure
established; allocating-process root cause and leak hypothesis unproven. To identify
the allocator, the next authorized diagnostic should be a bounded development/handwritten
soak with continuous host/process memory logging, without candidate inference or scoring.

## 3. Recoverable interruption versus terminal failure

| Event | Physical/data interpretation | Proposed version 2 action |
|---|---|---|
| RAM pressure, low disk, temporarily unavailable unchanged service; ledger intact | Recoverable infrastructure interruption | Stop dispatch, finish/terminate the active request within its existing deadline, checkpoint, PAUSED_RESOURCE |
| Process restart with an exact compatible ledger | Recoverable execution interruption | Reconcile durable records, preserve completed failures, resume only unexposed requests |
| Assigned request lost before durable completion | That request's operational failure; not permission to replace it | Record one unresolved result with unknown costs; never silently rerun it |
| Fingerprint/assignment mismatch, duplicate primary exposure, unrecoverable result ledger | Experiment-integrity failure | TERMINATED_INVALID; no automatic continuation |
| Existing >5% operational-error rule after 100 applicable completions | Existing protocol stop | Preserve that rule; terminal stop pending investigation, no replacement |
| Recovery deadline exhausted or explicit cancellation | Administrative termination | Report incomplete; do not perform confirmatory inference |

The old protocol put sustained RAM pressure in `operational_abort`, while allowing only
brief recoverable pauses elsewhere. The observed event is **technically recoverable**
but **administratively terminal under version 1's recorded rule**. It does not by itself
invalidate its individual assignments or stored outcomes. Equally, restoring RAM does
not retroactively make version 1 compliant with a different stopping rule.

An outcome-independent scheduling interruption does not inherently destroy randomization.
The important safeguards are fixed membership/horizon, no selective exclusions or retries,
unchanged scientific rules, and complete prospective documentation. Prior responses
that described an abort as intrinsically invalid under every possible future design
were too broad: the restriction here came from version 1's protocol and its incomplete
status, not a mathematical rule that RAM pressure necessarily biases all observations.

## 4. Proposed operational amendment for a new version

This changes **orchestration and interruption classification only**. Preserve both
pipelines, all model/prompt/retriever/context/agent limits, sample size **4000**, resolution
`EM == 1 or F1 >= 0.8`, 50/50 sticky allocation, alpha .05, target power .8, practical
gain 5pp, and every scientific guardrail/statistical test in the original SAP.
Do not overwrite the original YAML, freeze, hashes, outcomes or MLflow statuses.

### Prospective state machine

`FROZEN → READY → RUNNING → DRAINING → PAUSED_RESOURCE → RECOVERING → READY`.
`COMPLETED` requires all 4000 terminal primary records; unrecoverable integrity failures
go to `TERMINATED_INVALID`. Pause/resume is not a new experiment, new sample, new
assignment, or a reset of accumulated failures/tokens.

Proposed scheduler settings, to be approved before execution:

- Monitor available RAM every **1 second**, independently of request completion; persist
  UTC plus monotonic timestamps, RSS/private commit, pagefile/commit pressure, disk and
  periodic GPU readings. A gap above **5 seconds** invalidates a continuous-duration
  claim and pauses admission until stability is re-established.
- Preventive admission pause below **1.5 GiB for 5 seconds**. Keep the existing critical
  **512 MiB for 60 seconds** and disk **2 GiB** thresholds, but classify recoverable
  breaches as infrastructure pauses rather than automatically invalidating the experiment.
- Resume only after available RAM is at least **3 GiB for 60 seconds**, disk at least
  **2 GiB**, unchanged dependencies/fingerprints, intact durable logs and an idle backend.
  These are proposed scheduler headroom/hysteresis settings, **not changes to the
  latency/token/error guardrails**. The 3 GiB gate is a minimum, not a capacity proof.
- Before launch, require a development-only sustained load test with all services and
  both variants warm; demonstrate sufficient headroom at measured steady-state/peak
  memory. If that cannot be achieved on this host, free unrelated resources with the
  user's cooperation or use an adequately provisioned host with the same frozen stack.
  Do not shrink contexts, quantize a new model, alter batch settings, or disable limits.
- Keep one inference active. Pause future dispatch; do not suspend an active request's
  clock or extend its existing 300-second deadline. Keep B's 120-second operation limits,
  3 searches, 4 model calls and cumulative 20,000-token budget unchanged. Quarantine
  overdue work; restart only the owned backend after requests are settled and no worker
  can commit a late result. Do not overlap a replacement call with abandoned compute.
- Predeclare a **24-hour per-incident** and **72-hour cumulative** resource-pause limit.
  Exceeding it terminates administratively with incomplete status. These limits are
  proposed operational time limits and must not be chosen from answer performance.

### Durable exactly-once exposure

- Commit experiment/manifest/provenance and request intent before inference. Maintain
  explicit UNEXPOSED, INTENT_COMMITTED, IN_FLIGHT and TERMINAL states with transactional
  transitions and one process lease. A completed request never returns to UNEXPOSED.
- Persist each terminal response atomically, including failures and known/unknown actual
  costs; checkpoint state after every request and every pause/resume. Show user progress
  every 100 completions and expose resource-state updates during a long pause.
- On recovery, reconcile SQLite, cache, result files and checksums under the exact freeze.
  If completion exists but HTTP delivery was lost, recover it without inference. If an
  assigned operation is ambiguous/lost, conservatively finalize it unresolved rather
  than execute it again. Do not pretend exactly-once backend execution can be guaranteed
  across a crash between a durable intent and a non-transactional remote model call.
- Retain every eligible assigned unit and original outcome, including resource-related
  failures. No skipping difficult questions, dropping slow responses, replacement IDs,
  resalting, or rebalancing. Never exchange unknown tokens for zero.
- Preserve queue position through pauses. Run the same preregistered handwritten warmup
  procedure for both variants at every new runtime session, outside primary observations.
  Separate original request latency from pre-dispatch wait, replay, warmup and full wall
  time; report all of them so pauses cannot be hidden as a performance improvement.
- If a pause is caused more often by B, do not exempt B failures or resume selectively.
  Pauses may be treatment-associated; validity depends on finishing the fixed cohort
  and retaining every assigned outcome, not on assuming pauses are statistically independent.

### Outcome-independent decisions

The execution controller may inspect health, resource measurements, integrity and the
already specified operational-error counts. It must not calculate/inspect EM, F1,
resolution differences, confidence intervals, outcome p-values or winning subgroups.
Score only after the complete fixed horizon (or after terminal failure for a clearly
incomplete descriptive report). No early-success stop or conditional sample expansion.
Perform only the unchanged preplanned analyses at their planned later phase; this work
does not implement Phase 9/10. Publish unsuccessful/incomplete runs as well as successes.

## 5. Handling the 70 previously evaluated questions

The 70 include **54 bridge and 16 comparison** questions. Their assignments, predictions
and descriptive outcomes have already been inspected. They cannot honestly be described
as unseen. Removing them leaves **3930 questions: 3142 bridge/788 comparison**, not the
approved 4000 or original type counts. Neither padding with cache replays nor adding
pilot/development questions repairs that problem.

### Recommended practical option: new prospectively frozen randomized replication

Use the same original 4000-question fixed benchmark, unchanged scientific settings and
original type distribution, with a **new experiment ID, preregistered salt, unique user/
request namespace, fresh primary cache/ledger, and new outcome-independent assignment**.
For example, reserve the uncomputed name `o2_rag_ab_v2`; do not generate assignments or
try salts until the protocol is approved and frozen. Keep seed42 sampling order and
50/50 sticky hashing; accept the resulting allocation without balancing or retries.

Run all 4000 questions once in version 2, only their newly assigned variant. **Exclude all
version 1 responses and scores from version 2's primary analysis**, even if a question
receives the same variant or happens to produce the same deterministic answer. Never
substitute an old cache result for a new primary observation. Reset only owned model
runtime caches before the common warmup if needed; preserve all historical disk caches.
Old and new datasets remain separate, never pooled to claim 4070 independent units.

Prior question familiarity is disclosed, not erased. This can support a valid randomized
comparison **conditional on the fixed benchmark and the original unchanged scientific
choices**, provided assignment, inclusion, scheduling, analysis and publication do not
depend on the old outcomes; the new run is not selected from several favorable retries;
and original independence/interference assumptions remain reasonable. It is **not a
wholly untouched holdout**, nor a guarantee of unbiased generalization to new questions
or real users. There is no claim that a new ID alone removes bias. An independent review
of the frozen amendment and automated outcome-blind execution strengthen that separation.

This explicitly requires approval to re-execute the 70 as new version-2 units; it is not
a silent retry of completed version-1 requests. All 4000 new primary exposures must be
uncached and distinct within version 2. No new manifest or assignments were created here.

### If a completely untouched holdout is required

It is impossible to obtain 4000 never-evaluated questions from the current 3930 unseen
ones. At least **70 additional unused eligible questions** would be required (54 bridge,
16 comparison to preserve exact type counts). This requires separate authorization and
a prospectively specified, outcome-independent dataset extension, split isolation and
support-document coverage checks against the **unchanged shared corpus**. Feasibility
has not been established; new support documents must not be silently added to retrieval.
If eligible replacements do not exist under those constraints, a fresh unseen 4000-case
experiment cannot be promised without an explicitly approved dataset/corpus scope change.

### Lower-cost alternative: transparently amended continuation

Retaining the original 70 and completing only the remaining 3930 with identical original
assignments avoids duplicate work and can preserve a fixed-cohort randomized estimator
when the amendment is genuinely resource-only and not chosen from outcomes. However,
the amendment is now post-outcome-disclosure; it cannot be called compliance with the
original hard-abort rule, a fresh randomized replication or a fully outcome-blind
preregistration. Version 1's original abort record must remain. This option requires
explicit amendment approval, disclosure and statistical review; it is not the recommended
way to claim a new prospectively frozen experiment. Do not silently relabel the old abort.

## 6. Required gates before any launch

1. User approves the operational amendment and chooses fresh replication, new untouched
   data with separately approved eligibility, or a disclosed amended continuation.
2. Freeze the new version and explicitly disclose what was known from version 1. Verify
   scientific fields against the original design; no changed hypotheses, tests, metrics,
   thresholds, model, prompts, data size or outcome-driven changes are allowed.
3. Implement and regression-test pause/resume, per-request durability, crash ambiguity,
   mismatch rejection, model-deadline handling, unknown-token accounting and pause limits.
   Include proof that repeated low-RAM interruptions cannot erase failures or repeat work.
4. Run the bounded non-candidate memory diagnostic and readiness/loaded-headroom soak.
   Keep its metrics separate from experimental outcomes; do not treat a 10-second passive
   sample as proof that a multi-hour workload fits in RAM.
5. Approve/version the exact manifest, new identity and cache namespace, then verify
   fingerprints, no unwanted prior cache hits, cold-start/warmup symmetry, durable logs
   and resource gates. Run exactly one fixed-horizon experiment; no efficacy peeking.

**Nothing in this review launches, resumes, rerandomizes or changes the existing pipelines
or original experiment configuration.**

## Methodological and technical references

- [psutil memory documentation](https://psutil.readthedocs.io/stable/): available physical
  memory, free memory and process commit/residency are different quantities.
- [NIST randomized designs](https://www.itl.nist.gov/div898/handbook/pri/section3/pri331.htm):
  randomized allocation separates treatment assignment from experimental responses.
- [Center for Open Science preregistration guidance](https://www.cos.io/initiatives/prereg)
  and [transparent changes after analysis](https://www.cos.io/blog/preregistration-plan-not-prison):
  prior data knowledge and amendments must be disclosed; they cannot be made unseen later.
- [UK evaluation transparency guidance](https://www.gov.uk/government/publications/the-magenta-book/transparency-in-government-evaluation-research-t-i-g-e-r-html):
  preregistered protocols and explicit amendment histories support scrutiny of bias.

The restart recommendation is a conditional methodological assessment for this fixed
software benchmark, not a source's blanket endorsement of reusing unblinded data.
