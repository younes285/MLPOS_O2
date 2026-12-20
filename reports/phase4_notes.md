## Findings and limitations

- Corrected run 3 resolves 21/50 with B versus 19/50 with A: a descriptive gain of
  two questions, or four percentage points. EM is identical at 0.34; F1 is 0.536813
  versus 0.480880. No threshold, prompt or retrieval setting was tuned after this run.
- B's aggregate gain hides a bridge regression: 13/40 resolved versus A's 16/40.
  On the ten comparison questions B resolves 8/10 versus 3/10. The slice is small;
  this is not a shipping recommendation or the final randomized experiment.
- Both resolve 13 questions; B alone resolves eight, A alone six, both fail 23.
  B has 29 unresolved answers: nine attributed to retrieval and 20 to generation.
  There are no context-construction or operational failures in this measured pass.
- B searches more than once on 31 questions. Subsequent searches add a required
  document on six questions, four of which are resolved. Of 11 questions where A
  lacks full supporting-document coverage, B recovers full coverage on one but
  still fails to resolve it. B loses full coverage on two questions where A had it.
  Additional search therefore does not explain a general evidence-coverage gain.
- There are 36 rejected repeated queries. They consume LLM calls and are included
  in token/latency totals. The 20.69% invalid-action rate consists of these repeats;
  it is not an invalid-final-output rate. B reaches three searches on seven requests
  and four LLM calls on 28 requests; all 50 produce a final answer within limits.
- Both variants have zero timeout, malformed-final-output, service-error and measured
  token-budget-violation requests. All 50 B terminations are `final_answer`.
  Unresolved factual/normalization outcomes remain in the denominator. Adversarial
  regression tests separately verify deadline, late-response and budget rejection.
- B consumes 238,011 tokens versus A's 71,093; 4,760.22 versus 1,421.86 per question.
  Tokens per resolved question are 11,333.86 versus 3,741.74. Sum of request durations
  is 199.64 versus 104.95 seconds; time per resolved request 9.51 versus 5.52 seconds.
  These are local measurements, not estimates of API charges.
- Mean B latency is 3,992.79 ms versus A's 2,099.08 ms; p95 6,944.04 versus 3,300.38 ms.
  The pre-pass paired estimate was 104 seconds, while measured request time sums to
  304.59 seconds. Low free RAM and background applications limit precision. The
  original historical runs even reversed the latency ordering; no stable performance
  advantage is inferred. Outliers are retained and no request was rerun for its score.
- Corrected B resolves 42%, compared with 42% and 44% historically; EM 34% versus
  historical 40%/42%, F1 0.536813 versus 0.554222/0.560889. Correct enforcement adds
  remaining-time/token information to the existing budget text; this changes B's
  observable prompt. The historical controller had defects, so the numbers must not
  be pooled or used as corrected validation. Both originals are preserved unchanged.
- Valid citation identifiers do not establish factual entailment. B cites all gold
  supporting documents on only 24% of questions versus A's 40%, despite 100% valid IDs.
- Timeouts isolate request state and discard late results; Python cannot forcibly
  cancel arbitrary native code or a remote Ollama GPU job. Such computation may
  finish after the caller stops waiting. It cannot add evidence, retry, accept an
  answer or mutate the returned request. Native/OS scheduling adds small overhead.
- Actual token counts are recorded separately from conservative budget charges.
  On timeout or missing counts, backend token use cannot be measured exactly and
  is marked partial; no zero-cost assumption is made. All counts were complete in
  this real development pass.
- Pilot/candidate questions were not parsed, evaluated or used for tuning. Integrity
  checks only hash their bytes. Dataset, embedding and Variant A fingerprints are
  unchanged. No Phase 5 work or statistical significance tests were performed.

## DVC and reproducibility validation

The new `artifacts/phase4.dvc` pointer tracks 15 evidence files, 5,334,966 bytes,
including both original raw runs, historical exports and source snapshots, the
corrected raw run, smoke/warmup/session records and the 128-test XML record.
Sixteen objects were uploaded to the existing DagsHub remote. Explicit Phase 4,
baseline dataset and explicit embedding cloud checks all report in sync; local
data and pipelines are up to date. No old cache or artifact was deleted or rebuilt.
See `reports/phase4_versioning.json` and `reports/phase4_validation.json` for the
directory digest, preserved hashes, test counts and corrected-run identity.
