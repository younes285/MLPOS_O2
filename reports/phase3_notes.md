## Findings

- All required documents were retrieved for 39 of 50 questions, but only 18 of those 39 were
  resolved. Better retrieval alone would not fix most failures. One question was resolved
  without all its supporting documents.
- Of the 21 generation failures, 3 were refusals, 11 had partial word overlap with the gold
  answer and 7 were answered with no overlap. Some partial answers look acceptable to a reader
  (`Ed O'Neill`, `Japanese yen`, `517`) but stay unresolved because the rule was fixed in advance.
- Context construction lost no evidence: no document was excluded and the largest prompt was
  2,010 tokens, well under the limit.
- Comparison questions had a lower resolution rate and more refusals than bridge questions, but
  there are only 10 of them, so this difference is not reliable.
- All 45 answers cited valid supplied documents, yet many were wrong. Valid citation IDs do not
  mean that an answer is correct or supported.

## Known limitations

- Development set only: 50 questions, one sequential pass, no confidence intervals. The pilot and
  candidate questions were not opened.
- The prompt and settings were not changed after seeing these results.
- The question encoder runs on CPU and the LLM on GPU. Free RAM was low (about 1 to 2 GB) and
  other applications were running, so latency is indicative. Mean retrieval latency was higher
  than the 345 ms measured in Phase 2.
- The runtime estimate came from one short warmup question and was well below the measured time.
- HotpotQA normalization is strict: for example, `Mauthausen` scores zero against
  `Mauthausen–Gusen concentration camp`, because the en dash is not removed.
- Some gold labels look doubtful, such as the Dawn of the Dead question. They were not modified.
- Temperature 0 and a fixed seed reduce variation but do not guarantee identical output on other
  hardware or Ollama versions.
