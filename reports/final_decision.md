# Final decision: keep Classic RAG (Variant A)

**Decision:** Classic RAG (A) stays the default answering system. Agentic RAG (B) is not
deployed, either fully or for a subset of questions.

**What kind of decision this is:** an operational choice, not a statistical finding. The
experiment does not show that A is better than B, or that the two are equivalent. It shows
that B costs much more and did not answer more questions correctly. Under the rules we
fixed before the experiment, that outcome keeps the current system.

## The evidence

4,000 HotpotQA questions, each randomly and permanently assigned to one variant. Both
variants used the same model (`qwen2.5:3b-instruct-q4_K_M`), the same corpus and the same
retriever. Sources: [phase9_final_analysis.json](phase9_final_analysis.json) and
[phase8_v2_summary.json](phase8_v2_summary.json).

| Metric | A: Classic RAG | B: Agentic RAG | B compared with A |
| --- | ---: | ---: | --- |
| Questions assigned and completed | 2,072 | 1,928 | — |
| **Resolution rate** (EM = 1 or F1 ≥ 0.8) | **41.70%** | **40.98%** | −0.72 percentage points |
| Exact match | 37.84% | 37.29% | −0.55 pp |
| Mean F1 | 0.484 | 0.481 | −0.003 |
| Mean latency | 1.10 s | 2.27 s | 2.06× |
| p95 latency | 1.41 s | 3.62 s | 2.57× |
| Mean tokens per question | 1,400 | 4,394 | 3.14× |
| Tokens per resolved question | 3,357 | 10,725 | 3.20× |
| Refusals | 9.2% | 0.4% | B answers more often |
| Invalid outputs | 0.14% | 0.67% | — |
| Operational errors and timeouts | 0 | 0 | — |

By question type, B resolved fewer bridge questions (37.0% vs 39.2%) and more comparison
questions (57.1% vs 51.4%). These are descriptive figures only. The pre-registered plan
allowed a subset deployment only after a significant overall result plus corrected subgroup
tests, so this pattern does not justify deploying B for comparison questions.

## Guardrails fixed before the experiment

| Guardrail for B | Limit | Observed | Exploratory interval* | Status* |
| --- | --- | --- | --- | --- |
| p95 latency | ≤ 5,000 ms | 3,625 ms | 3,454–3,769 ms | within |
| p95 latency relative to A | ≤ 2× | 2.57× | 2.44–2.68× | **exceeds** |
| Mean tokens | ≤ 3,000 | 4,394 | 4,284–4,502 | **exceeds** |
| Mean tokens relative to A | ≤ 2× | 3.14× | 3.05–3.23× | **exceeds** |
| Operational error rate | ≤ 1% | 0% | 0–0.3% | within |

\*Pre-registered method: bootstrap with 20,000 replicates and seed 42, Clopper-Pearson for
errors, family confidence 95% across 18 conditions. These intervals are exploratory (see
below); they cannot formally pass or fail the experiment. The direction is unambiguous
anyway: for the three exceeded guardrails, even the lower end of the interval is over the limit.

## The limitation, stated plainly

**The results are descriptive only. The pre-registered tests were computed, but only as
exploratory numbers. They cannot support a claim of superiority, equivalence or shipping.**

The reason: the first run of the experiment was stopped after 70 questions because the
machine ran out of memory. A fresh 4,000-question run was then approved and completed, with
a 512 MiB cap on the model's prompt cache. Everything else stayed the same, and the 70 early
results were discarded. However, those 70 questions had already been seen, so the final
sample is not a completely untouched holdout, and the runtime conditions changed during the
experiment. Under the analysis plan frozen in advance, those two facts rule out
confirmatory claims.

The tests named in the plan were run exactly as specified
([phase12_exploratory_statistics.json](phase12_exploratory_statistics.json), script
`scripts/exploratory_statistics.py`):

| Test (pre-registered) | Result (exploratory) |
| --- | --- |
| Resolution, two-proportion z-test | B − A = −0.72 pp, z = −0.46, p = 0.64; 95% Newcombe CI −3.77 to +2.33 pp |
| Latency, Welch t-test (Holm) | B − A = +1,168 ms, 95% CI 1,135 to 1,202 ms, p < 10⁻³⁰⁰ |
| Tokens, Welch t-test (Holm) | B − A = +2,995, 95% CI 2,922 to 3,068, p < 10⁻³⁰⁰ |
| Bridge questions | −2.15 pp, 95% CI −5.51 to +1.22, Holm p = 0.21 |
| Comparison questions | +5.73 pp, 95% CI −1.16 to +12.54, Holm p = 0.21 |
| Type interaction | +7.89 pp, unadjusted p = 0.044, Holm p = 0.13 |
| Sample-ratio mismatch | χ² = 5.18, p = 0.023, above the 0.001 threshold: no anomaly |

Read as exploratory evidence, these support the decision rather than change it. The
resolution difference is small and uncertain, and the whole interval lies below the +5 point
improvement B needed. The cost and latency increases are large and precisely estimated.
Under the plan's gatekeeping rule, subgroup results count only after a positive primary
result, so the comparison-question pattern stays a hypothesis for a future study.

What this means in practice:

- We **cannot** claim that A is significantly better than B, or that they perform the same.
- We **can** say that B did not answer more questions correctly in this run, and that it
  used about 3× the tokens and 2× the time.
- Traffic allocation was checked and is sound: a sample-ratio check found no anomaly
  (p = 0.023 against the pre-set 0.001 threshold).
- "Satisfaction" is approximated from answer correctness (EM/F1). No human feedback was
  collected.

## Why "keep A" follows from the rules

The plan, frozen before the experiment, allowed shipping B only if **all** of these held:

1. a valid, completed experiment;
2. an overall two-sided p < 0.05 with a positive confidence-interval lower bound;
3. an observed improvement of at least 5 percentage points;
4. all guardrails passing.

None of these is met. Condition 1 fails because of the abort, and condition 3 fails because
B was 0.72 points lower, not 5 higher. For an invalid or inconclusive result, the plan's
fallback is to keep the current system, so A stays.

## What would change this decision

A new, pre-registered experiment on untouched questions, run without the abort. B would need
to show a significant improvement of at least 5 points with its cost and latency inside the
guardrails. Given the 3× token cost observed here, B would most likely need a cheaper agent
loop first, for example fewer LLM calls per question (B averaged 3.4).

## Monitoring

The Grafana dashboard (`http://127.0.0.1:3000/d/o2-final`) shows these frozen results
labelled as historical, alongside live health of the API, Qdrant and Ollama. Setup is
described in the [Phase 9 report](phase9_final_report.md), and validation in the
[Phase 11 report](phase11_verification.md).
