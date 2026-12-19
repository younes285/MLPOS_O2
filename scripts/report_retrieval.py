"""Build evidence-based Phase 2 report and provisional shared configuration."""
import json
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

root = Path(__file__).resolve().parents[1]
results = json.loads((root / 'reports/phase2_evaluation.json').read_bytes())
index = json.loads((root / 'reports/phase2_index.json').read_bytes())
current = json.loads((root / 'configs/retrieval.json').read_bytes())
summary = json.loads((root / 'reports/dataset_summary.json').read_bytes())
if results['config'] != current or results['manifest']['collection'] != index['collection']:
    raise ValueError('Evaluation does not match current configuration/index')
if results['dataset_sha256'] != summary['fingerprints']['dataset_sha256'] or len(results['per_question']) != 400:
    raise ValueError('Incomplete evaluation or wrong dataset revision')
overall = [r for r in results['aggregate'] if r['slice'] == 'all']
best_hit = max(r['all_support_hit'] for r in overall)
eligible = [r for r in overall if r['all_support_hit'] >= best_hit - .0200001]
best_recall = max(r['recall'] for r in eligible)
eligible = [r for r in eligible if r['recall'] >= best_recall - .0200001]
selected = min(eligible, key=lambda r: (r['mean_latency_ms'], r['k'], r['mode']))
alternative = next(r for r in overall if r['mode'] != selected['mode'] and r['k'] == selected['k'])
selection = {'version': 1, 'provisional': True, 'mode': selected['mode'], 'top_k': selected['k'],
             'dataset_sha256': results['dataset_sha256'],
             'collection': index['collection'], 'config': results['config'],
             'corpus_sha256': index['manifest']['corpus_sha256'],
             'selection_rule': 'Within 1 development question (0.02) of best all-support hit, then within 0.02 of best eligible recall, then lowest mean latency and smallest K',
             'measured_metrics': selected}
tests = ET.parse(root / 'artifacts/phase2_tests.xml').getroot()
counts = {k: sum(int(s.get(k, 0)) for s in tests.iter('testsuite')) for k in ('tests', 'failures', 'errors', 'skipped')}
if counts['tests'] < 32 or counts['failures'] or counts['errors'] or counts['skipped']:
    raise ValueError('Full validation must pass without skipped integration tests')
(root / 'configs/selected_retriever.json').write_text(json.dumps(selection, indent=2) + '\n')
m = index['manifest']
lines = ['# Phase 2 retrieval infrastructure and evaluation', '',
    'Phase 2 only: embeddings, global retrieval and development evaluation. No answer generation or A/B experiment.', '',
    '## Architecture and indexed data', '',
    f"Pinned model `{m['config']['model']}` revision `{m['config']['revision']}`; {m['dimension']}-dimensional normalized embeddings.",
    f"Corpus SHA-256: `{m['corpus_sha256']}`. Original dataset IDs/splits/fingerprints preserved.",
    f"Combined dataset SHA-256: `{results['dataset_sha256']}`. Development file SHA-256: `{results['development_sha256']}`.",
    f"Documents: **{m['documents']:,}**; indexed vectors/chunks: **{index['points']:,}**. Token limit: {m['config']['max_tokens']}; maximum observed input: {m['max_observed_tokens']}; truncations: {m['truncations']}.",
    f"Embedding pipeline duration (model load, chunking, token audit and encoding): {m['embedding_seconds']:.2f} seconds.",
    f"Indexing plus complete mapping checks and second idempotency pass: {index['seconds_including_idempotency_pass']:.2f} seconds.",
    f"Collection: `{index['collection']}`. Qdrant Docker v1.13.4, persistent named volume, loopback HTTP; readiness companion polls /readyz.", '',
    f"Server collection status: {index.get('collection_status', 'not recorded')}; HNSW-accelerated vectors reported by Qdrant: {index.get('hnsw_indexed_vectors', 'not recorded')}. The stored-vector count above is distinct from this acceleration counter. " + ('This run used Qdrant plain cosine scanning under the default optimizer thresholds; all stored vectors remain searchable. No HNSW speed benefit is claimed.' if index.get('hnsw_indexed_vectors') == 0 else 'Qdrant reported graph acceleration for the stated subset of stored vectors.'), '',
    'BGE inputs include titles and sentence text only. Greedy sentence windows have no overlap; oversized sentences split at word/character spans without losing original sentence-index mappings. Retrieval groups chunks by original document before fusion/scoring.', '',
    'R1 dense: cosine similarity, best chunk per document. R2 hybrid: full-document BM25 + dense ranking fused with RRF. Both search all corpus documents without question-specific filters. Versioned UUIDv5 points and manifest hashes prevent incompatible index reuse. Indexing repeated twice with unchanged count and full point mappings verified.', '',
    'R3 reranking omitted from this initial comparison to bound resource use after prolonged model/dependency downloads and CPU fallback. No reranking quality or speed benefit is claimed.', '',
    '## Execution hardware', '', '```json', json.dumps(results['hardware'], indent=2), '```', '',
    'The hardware record distinguishes visible NVIDIA devices from usable CUDA in the pinned PyTorch runtime. CPU fallback uses eight PyTorch threads when CUDA is unavailable; GPU presence alone is not treated as runtime compatibility.', '',
    '## Evaluation protocol', '',
    'Only 50 development questions (40 bridge, 10 comparison) were used. No pilot or candidate-pool questions were used for tuning. Three warmups per mode precede one timed search per question/mode; execution order alternates. Cold model/BM25 construction excluded; query encoding, network retrieval and fusion included. Top-10 unique-document prefixes are scored at K=3/5/8/10; latency therefore repeats across K. These are not separate K-specific latency runs.', '',
    'Ground truth is the set of supporting-document IDs. Metrics are macro-averaged across questions. Recall divides retrieved relevant documents by required documents; precision divides by K; MRR is first relevant reciprocal rank within K. All-support hit requires every required document. p95 uses linear interpolation. Ground truth, type and answer never enter retriever inputs. R1 requests top-10 document groups directly; R2 requests the configured dense/BM25 candidate pools before fusion. Single-pass results and one development split do not establish statistical significance.', '',
    '| Mode | K | Slice | N | Recall | Precision | MRR | All support | Mean ms | Median ms | p95 ms |',
    '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in results['aggregate']:
    lines.append(f"| {r['mode']} | {r['k']} | {r['slice']} | {r['n']} | {r['recall']:.4f} | {r['precision']:.4f} | {r['mrr']:.4f} | {r['all_support_hit']:.4f} | {r['mean_latency_ms']:.2f} | {r['median_latency_ms']:.2f} | {r['p95_latency_ms']:.2f} |")
lines += ['', '## Provisional shared retriever', '',
    f"Recommend **{selected['mode']} at K={selected['k']}**: measured all-support hit {selected['all_support_hit']:.4f}, recall {selected['recall']:.4f}, mean latency {selected['mean_latency_ms']:.2f} ms.",
    f"At the same K, {alternative['mode']} has recall {alternative['recall']:.4f}, all-support hit {alternative['all_support_hit']:.4f}, MRR {alternative['mrr']:.4f} and mean latency {alternative['mean_latency_ms']:.2f} ms. The recommendation prioritizes complete multihop support before latency. Relative to that alternative, mean latency changes by {selected['mean_latency_ms'] - alternative['mean_latency_ms']:+.2f} ms/query and complete-support questions by {(selected['all_support_hit'] - alternative['all_support_hit']) * 50:+.0f} out of 50. Selected MRR is {selected['mrr']:.4f} versus {alternative['mrr']:.4f}; this is not a universal improvement across metrics. The faster alternative remains available.",
    selection['selection_rule'] + '. This explicit heuristic trades at most one development question in all-support hit for latency/context savings; it is not a power analysis. Alternatives remain in configs/retrieval.json and the complete measured table. Reassess during approved end-to-end offline RAG evaluation.', '',
    'Selected configuration is versioned in configs/selected_retriever.json. Both future variants must use it with the same global corpus. Structured JSON results retain parameters, per-question outcomes, examples, hardware, corpus/model identifiers and latency; no existing MLflow installation/service was available.', '',
    '## Example development search results', '', 'Query: ' + results['example_query'], '']
for mode, hits in results['examples'].items():
    lines += [f'### {mode}', '']
    for hit in hits:
        lines += [f"- Rank {hit['rank']}: **{hit['title']}**, `{hit['document_id']}`, score {hit['score']:.6f}. {hit['text'][:180].replace(chr(10), ' ').rstrip()}"]
lines += ['', '## Validation, errors and limitations', '',
    f"Full pytest result: {counts['tests']} tests, {counts['failures']} failures, {counts['errors']} errors, {counts['skipped']} skipped. Includes all Phase 1 tests, retrieval unit tests, full-data fingerprint preservation and actual populated-Qdrant tests for dense/hybrid retrieval, dimensions and coverage.", '',
    'Initial compilation error was fixed before execution. Docker daemon initially unavailable; started installed Docker Desktop. Whole-file model/PyTorch/SciPy transfers stalled; resumed bounded ranged transfers and verified final checksums against the pinned model LFS object and uv.lock. The first lightweight pytest run had one temporary-directory permission setup error; workspace-local --basetemp resolved it. The corrected lightweight run passed 29 tests with three integration tests intentionally skipped pending population; the full result above supersedes it. Local in-memory Qdrant warns that payload indexes have no effect; real Docker Qdrant indexing was separately verified.', '',
    'Hardware load and timing noise affect this single-host benchmark. Execution-tool connections reset during embedding preparation while the external model process continued; embedding elapsed time includes observed host pauses. Deterministic settings do not guarantee bit-identical floating-point vectors across different hardware/library builds. No reranker, final experiment, LLM generation, routing or monitoring implemented. Model weights and Qdrant storage remain local/ignored; embeddings are versioned through DVC. DVC synchronization and GitHub publication are verified separately during final validation.', '',
    'Sources: [pinned BGE model card](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a), [Qdrant installation](https://qdrant.tech/documentation/installation/).']
(root / 'reports/phase2_retrieval.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
proof_path = root / 'reports/phase2_versioning.json'
if proof_path.exists():
    proof = json.loads(proof_path.read_bytes())
    if proof['vectors_sha256'] != m['vectors_sha256'] or proof['chunks_sha256'] != m['chunks_sha256']:
        raise ValueError('DVC synchronization evidence belongs to different embeddings')
    if hashlib.sha256((root / 'artifacts/retrieval/manifest.json').read_bytes()).hexdigest() != proof['manifest_sha256']:
        raise ValueError('DVC manifest proof is stale')
    if hashlib.sha256((root / 'artifacts/retrieval.dvc').read_bytes().replace(b'\r\n', b'\n')).hexdigest() != proof['pointer_lf_sha256']:
        raise ValueError('DVC pointer proof is stale')
    with (root / 'reports/phase2_retrieval.md').open('a', encoding='utf-8') as handle:
        handle.write('\n## DVC synchronization evidence\n\n')
        handle.write(f"Verified on {proof['verified_on']}: explicit `artifacts/retrieval.dvc` cloud status and baseline cloud status both returned empty mappings after {proof['uploaded_objects']} objects were pushed to `dagshub`. The pointer tracks {proof['artifact_files']} files / {proof['artifact_bytes']:,} bytes. See reports/phase2_versioning.json for fingerprints. Credentials remain in ignored local configuration.\n")
print(json.dumps(selection, indent=2))
