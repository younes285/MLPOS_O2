# Phase 2 retrieval infrastructure and evaluation

Phase 2 only: embeddings, global retrieval and development evaluation. No answer generation or A/B experiment.

## Architecture and indexed data

Pinned model `BAAI/bge-small-en-v1.5` revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`; 384-dimensional normalized embeddings.
Corpus SHA-256: `f19026ff240181334d7bc35398a9a163b2b943e3840608c5570f3617d4ee4b17`. Original dataset IDs/splits/fingerprints preserved.
Combined dataset SHA-256: `5fcc49d07a213596f311580941b2ade0889c1af7ac9e641be2ec695bad9f3843`. Development file SHA-256: `695a7d852b2566dabd5d7cee276be347684ec8dc717b7bff544af915ddb80b9b`.
Documents: **39,369**; indexed vectors/chunks: **39,449**. Token limit: 512; maximum observed input: 512; truncations: 0.
Embedding pipeline duration (model load, chunking, token audit and encoding): 7802.92 seconds.
Indexing plus complete mapping checks and second idempotency pass: 47.44 seconds.
Collection: `hotpot_419115ab1c8f4787b4f96f848cc71201f3eb29d2bd106ee387c2af56e05cb3ba`. Qdrant Docker v1.13.4, persistent named volume, loopback HTTP; readiness companion polls /readyz.

Server collection status: green; HNSW-accelerated vectors reported by Qdrant: 0. The stored-vector count above is distinct from this acceleration counter. This run used Qdrant plain cosine scanning under the default optimizer thresholds; all stored vectors remain searchable. No HNSW speed benefit is claimed.

BGE inputs include titles and sentence text only. Greedy sentence windows have no overlap; oversized sentences split at word/character spans without losing original sentence-index mappings. Retrieval groups chunks by original document before fusion/scoring.

R1 dense: cosine similarity, best chunk per document. R2 hybrid: full-document BM25 + dense ranking fused with RRF. Both search all corpus documents without question-specific filters. Versioned UUIDv5 points and manifest hashes prevent incompatible index reuse. Indexing repeated twice with unchanged count and full point mappings verified.

R3 reranking omitted from this initial comparison to bound resource use after prolonged model/dependency downloads and CPU fallback. No reranking quality or speed benefit is claimed.

## Execution hardware

```json
{
  "device": "cpu",
  "cpu": "AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD",
  "logical_cpus": 16,
  "model_load_source": "pinned_local_snapshot",
  "ram_bytes": 16558178304,
  "torch": "2.6.0+cpu",
  "torch_cuda": null,
  "cpu_fallback": "CUDA unavailable in installed PyTorch/runtime",
  "gpu": null,
  "platform": "Windows-10-10.0.26300-SP0",
  "torch_threads": 8,
  "visible_nvidia_gpus": "NVIDIA GeForce RTX 3060 Laptop GPU, 566.07, 6144 MiB"
}
```

The hardware record distinguishes visible NVIDIA devices from usable CUDA in the pinned PyTorch runtime. CPU fallback uses eight PyTorch threads when CUDA is unavailable; GPU presence alone is not treated as runtime compatibility.

## Evaluation protocol

Only 50 development questions (40 bridge, 10 comparison) were used. No pilot or candidate-pool questions were used for tuning. Three warmups per mode precede one timed search per question/mode; execution order alternates. Cold model/BM25 construction excluded; query encoding, network retrieval and fusion included. Top-10 unique-document prefixes are scored at K=3/5/8/10; latency therefore repeats across K. These are not separate K-specific latency runs.

Ground truth is the set of supporting-document IDs. Metrics are macro-averaged across questions. Recall divides retrieved relevant documents by required documents; precision divides by K; MRR is first relevant reciprocal rank within K. All-support hit requires every required document. p95 uses linear interpolation. Ground truth, type and answer never enter retriever inputs. R1 requests top-10 document groups directly; R2 requests the configured dense/BM25 candidate pools before fusion. Single-pass results and one development split do not establish statistical significance.

| Mode | K | Slice | N | Recall | Precision | MRR | All support | Mean ms | Median ms | p95 ms |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 3 | all | 50 | 0.8200 | 0.5467 | 0.9700 | 0.6400 | 40.46 | 37.02 | 57.67 |
| dense | 3 | bridge | 40 | 0.8000 | 0.5333 | 0.9625 | 0.6000 | 40.87 | 37.23 | 59.49 |
| dense | 3 | comparison | 10 | 0.9000 | 0.6000 | 1.0000 | 0.8000 | 38.83 | 36.36 | 52.96 |
| dense | 5 | all | 50 | 0.8500 | 0.3400 | 0.9700 | 0.7000 | 40.46 | 37.02 | 57.67 |
| dense | 5 | bridge | 40 | 0.8375 | 0.3350 | 0.9625 | 0.6750 | 40.87 | 37.23 | 59.49 |
| dense | 5 | comparison | 10 | 0.9000 | 0.3600 | 1.0000 | 0.8000 | 38.83 | 36.36 | 52.96 |
| dense | 8 | all | 50 | 0.8700 | 0.2175 | 0.9700 | 0.7400 | 40.46 | 37.02 | 57.67 |
| dense | 8 | bridge | 40 | 0.8500 | 0.2125 | 0.9625 | 0.7000 | 40.87 | 37.23 | 59.49 |
| dense | 8 | comparison | 10 | 0.9500 | 0.2375 | 1.0000 | 0.9000 | 38.83 | 36.36 | 52.96 |
| dense | 10 | all | 50 | 0.8700 | 0.1740 | 0.9700 | 0.7400 | 40.46 | 37.02 | 57.67 |
| dense | 10 | bridge | 40 | 0.8500 | 0.1700 | 0.9625 | 0.7000 | 40.87 | 37.23 | 59.49 |
| dense | 10 | comparison | 10 | 0.9500 | 0.1900 | 1.0000 | 0.9000 | 38.83 | 36.36 | 52.96 |
| hybrid | 3 | all | 50 | 0.7000 | 0.4667 | 0.9100 | 0.4600 | 344.65 | 347.49 | 457.53 |
| hybrid | 3 | bridge | 40 | 0.6750 | 0.4500 | 0.9250 | 0.4000 | 356.21 | 351.72 | 471.64 |
| hybrid | 3 | comparison | 10 | 0.8000 | 0.5333 | 0.8500 | 0.7000 | 298.38 | 303.27 | 374.33 |
| hybrid | 5 | all | 50 | 0.8000 | 0.3200 | 0.9140 | 0.6400 | 344.65 | 347.49 | 457.53 |
| hybrid | 5 | bridge | 40 | 0.7875 | 0.3150 | 0.9300 | 0.6000 | 356.21 | 351.72 | 471.64 |
| hybrid | 5 | comparison | 10 | 0.8500 | 0.3400 | 0.8500 | 0.8000 | 298.38 | 303.27 | 374.33 |
| hybrid | 8 | all | 50 | 0.8900 | 0.2225 | 0.9207 | 0.7800 | 344.65 | 347.49 | 457.53 |
| hybrid | 8 | bridge | 40 | 0.8750 | 0.2188 | 0.9342 | 0.7500 | 356.21 | 351.72 | 471.64 |
| hybrid | 8 | comparison | 10 | 0.9500 | 0.2375 | 0.8667 | 0.9000 | 298.38 | 303.27 | 374.33 |
| hybrid | 10 | all | 50 | 0.8900 | 0.1780 | 0.9207 | 0.7800 | 344.65 | 347.49 | 457.53 |
| hybrid | 10 | bridge | 40 | 0.8750 | 0.1750 | 0.9342 | 0.7500 | 356.21 | 351.72 | 471.64 |
| hybrid | 10 | comparison | 10 | 0.9500 | 0.1900 | 0.8667 | 0.9000 | 298.38 | 303.27 | 374.33 |

## Provisional shared retriever

Recommend **hybrid at K=8**: measured all-support hit 0.7800, recall 0.8900, mean latency 344.65 ms.
At the same K, dense has recall 0.8700, all-support hit 0.7400, MRR 0.9700 and mean latency 40.46 ms. The recommendation prioritizes complete multihop support before latency. Relative to that alternative, mean latency changes by +304.19 ms/query and complete-support questions by +2 out of 50. Selected MRR is 0.9207 versus 0.9700; this is not a universal improvement across metrics. The faster alternative remains available.
Within 1 development question (0.02) of best all-support hit, then within 0.02 of best eligible recall, then lowest mean latency and smallest K. This explicit heuristic trades at most one development question in all-support hit for latency/context savings; it is not a power analysis. Alternatives remain in configs/retrieval.json and the complete measured table. Reassess during approved end-to-end offline RAG evaluation.

Selected configuration is versioned in configs/selected_retriever.json. Both future variants must use it with the same global corpus. Structured JSON results retain parameters, per-question outcomes, examples, hardware, corpus/model identifiers and latency; no existing MLflow installation/service was available.

## Example development search results

Query: Which Walt Disney film was produced first, The Apple Dumpling Gang or Something Wicked This Way Comes?

### dense

- Rank 1: **Something Wicked This Way Comes (film)**, `doc_6653c452c18ba97fdd14cf51e948b02c81f3fffba3bf3c3754021a74a7df5c7f`, score 0.723289. Something Wicked This Way Comes (film) Something Wicked This Way Comes is a 1983 American horror fantasy film directed by Jack Clayton and produced by Walt Disney Productions from
- Rank 2: **The Apple Dumpling Gang (film)**, `doc_1db208037b6f7f3933721e687a124f303410e4f8281ca617dd9a982f7392fe3e`, score 0.673025. The Apple Dumpling Gang (film) The Apple Dumpling Gang is a 1975 American comedy-western film produced by Walt Disney Productions about a slick gambler named Russell Donovan (Bill
- Rank 3: **Something Wicked This Way Comes (novel)**, `doc_4e2c118d2ff8363571be0dd8012a288155fc4ca6e104d5b28814ccdaf8fb280d`, score 0.671788. Something Wicked This Way Comes (novel) Something Wicked This Way Comes is a 1962 dark fantasy novel by Ray Bradbury. It is about 13-year-old best friends, Jim Nightshade and Willi
### hybrid

- Rank 1: **Something Wicked This Way Comes (film)**, `doc_6653c452c18ba97fdd14cf51e948b02c81f3fffba3bf3c3754021a74a7df5c7f`, score 0.032787. Something Wicked This Way Comes (film) Something Wicked This Way Comes is a 1983 American horror fantasy film directed by Jack Clayton and produced by Walt Disney Productions from
- Rank 2: **The Apple Dumpling Gang (film)**, `doc_1db208037b6f7f3933721e687a124f303410e4f8281ca617dd9a982f7392fe3e`, score 0.032002. The Apple Dumpling Gang (film) The Apple Dumpling Gang is a 1975 American comedy-western film produced by Walt Disney Productions about a slick gambler named Russell Donovan (Bill
- Rank 3: **The Apple Dumpling Gang Rides Again**, `doc_a98107b5d2cdd3dbbd94c78d93c50622441f0d37f50332da1d921e34a74f90df`, score 0.031250. The Apple Dumpling Gang Rides Again The Apple Dumpling Gang Rides Again is a 1979 American comedy-western film produced by Walt Disney Productions and a sequel to "The Apple Dumpli

## Validation, errors and limitations

Full pytest result: 32 tests, 0 failures, 0 errors, 0 skipped. Includes all Phase 1 tests, retrieval unit tests, full-data fingerprint preservation and actual populated-Qdrant tests for dense/hybrid retrieval, dimensions and coverage.

Initial compilation error was fixed before execution. Docker daemon initially unavailable; started installed Docker Desktop. Whole-file model/PyTorch/SciPy transfers stalled; resumed bounded ranged transfers and verified final checksums against the pinned model LFS object and uv.lock. The first lightweight pytest run had one temporary-directory permission setup error; workspace-local --basetemp resolved it. The corrected lightweight run passed 29 tests with three integration tests intentionally skipped pending population; the full result above supersedes it. Local in-memory Qdrant warns that payload indexes have no effect; real Docker Qdrant indexing was separately verified.

Hardware load and timing noise affect this single-host benchmark. Execution-tool connections reset during embedding preparation while the external model process continued; embedding elapsed time includes observed host pauses. Deterministic settings do not guarantee bit-identical floating-point vectors across different hardware/library builds. No reranker, final experiment, LLM generation, routing or monitoring implemented. Model weights and Qdrant storage remain local/ignored; embeddings are versioned through DVC. DVC synchronization and GitHub publication are verified separately during final validation.

Sources: [pinned BGE model card](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a), [Qdrant installation](https://qdrant.tech/documentation/installation/).

## DVC synchronization evidence

Verified on 2026-12-19: explicit `artifacts/retrieval.dvc` cloud status and baseline cloud status both returned empty mappings after 4 objects were pushed to `dagshub`. The pointer tracks 3 files / 96,339,982 bytes. See reports/phase2_versioning.json for fingerprints. Credentials remain in ignored local configuration.
