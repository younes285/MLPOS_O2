"""Phase 2 CLI; no pilot/candidate question files are opened for retrieval evaluation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
os.environ.setdefault('HF_HOME', str(ROOT / '.model-cache'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import psutil
from qdrant_client import QdrantClient
from rag_data.retrieval import Retriever, chunk_corpus, index, sha, validate_vectors


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def metrics(ranked, relevant, k):
    ranked = list(dict.fromkeys(ranked))[:k]
    if not relevant:
        raise ValueError('Evaluation requires supporting documents')
    hits = len(set(ranked) & relevant)
    return {'recall': hits / len(relevant), 'precision': hits / k,
            'mrr': next((1 / i for i, d in enumerate(ranked, 1) if d in relevant), 0),
            'all_support_hit': float(relevant <= set(ranked))}


def load_encoder(config):
    import torch
    from sentence_transformers import SentenceTransformer
    torch.manual_seed(config['seed'])
    torch.use_deterministic_algorithms(True)
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    device = 'cpu'
    fallback = None
    if torch.cuda.is_available():
        try:
            torch.ones(1, device='cuda').sum().item()
            device = 'cuda'
        except RuntimeError as error:
            fallback = type(error).__name__
    else:
        fallback = 'CUDA unavailable in installed PyTorch/runtime'
    snapshot = Path(os.environ['HF_HOME']) / 'hub' / ('models--' + config['model'].replace('/', '--')) / 'snapshots' / config['revision']
    required = ('modules.json', 'config.json', '1_Pooling/config.json', 'model.safetensors', 'tokenizer.json')
    local_snapshot = all((snapshot / name).exists() for name in required)
    model = SentenceTransformer(str(snapshot) if local_snapshot else config['model'],
                                revision=config['revision'], device=device, trust_remote_code=False)
    model.max_seq_length = config['max_tokens']
    hardware = {'device': device, 'cpu': platform.processor(), 'logical_cpus': os.cpu_count(),
                'model_load_source': 'pinned_local_snapshot' if local_snapshot else 'revision_pinned_hub',
                'ram_bytes': psutil.virtual_memory().total,
                'torch': torch.__version__, 'torch_cuda': torch.version.cuda, 'cpu_fallback': fallback,
                'gpu': torch.cuda.get_device_name(0) if device == 'cuda' else None,
                'platform': platform.platform(), 'torch_threads': torch.get_num_threads()}
    try:
        probe = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                                '--format=csv,noheader'], capture_output=True, text=True, timeout=10)
        hardware['visible_nvidia_gpus'] = probe.stdout.strip() if probe.returncode == 0 else None
    except (FileNotFoundError, subprocess.TimeoutExpired):
        hardware['visible_nvidia_gpus'] = None
    return model, hardware


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['embed', 'index', 'search', 'evaluate'])
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--url', default='http://127.0.0.1:6333')
    parser.add_argument('--mode', choices=['dense', 'hybrid'])
    parser.add_argument('--query')
    parser.add_argument('--top-k', type=int)
    args = parser.parse_args()
    config = json.loads((ROOT / 'configs/retrieval.json').read_bytes())
    if args.batch_size is not None:
        config['batch_size'] = args.batch_size
    if any(type(config[key]) is not int or config[key] <= 0 for key in
           ('batch_size', 'dimension', 'max_tokens', 'dense_candidates', 'bm25_candidates', 'rrf_constant')):
        raise ValueError('Retrieval numeric parameters must be positive integers')
    summary = json.loads((ROOT / 'reports/dataset_summary.json').read_bytes())
    fingerprint = sha(ROOT / 'data/processed/corpus.json')
    if fingerprint != summary['fingerprints']['corpus.json']:
        raise ValueError('Validated corpus fingerprint changed')
    artifacts = ROOT / 'artifacts/retrieval'
    if args.command == 'embed':
        start = time.perf_counter()
        encoder, hardware = load_encoder(config)
        corpus = json.loads((ROOT / 'data/processed/corpus.json').read_bytes())
        chunks = chunk_corpus(corpus, encoder.tokenizer, config['max_tokens'])
        if {c['document_id'] for c in chunks} != {d['document_id'] for d in corpus}:
            raise ValueError('Incomplete corpus-to-chunk coverage')
        lengths = [len(encoder.tokenizer.encode(c['text'])) for c in chunks]
        if max(lengths) > encoder.max_seq_length:
            raise ValueError('Embedding inputs would be truncated')
        vectors = encoder.encode([c['text'] for c in chunks], batch_size=config['batch_size'],
                                 normalize_embeddings=True, show_progress_bar=True, convert_to_numpy=True)
        validate_vectors(vectors, len(chunks), config['dimension'])
        write(artifacts / 'chunks.json', chunks)
        np.save(artifacts / 'embeddings.npy', vectors)
        identity = {'corpus_sha256': fingerprint, 'config': config, 'chunks_sha256': sha(artifacts / 'chunks.json'),
                    'vectors_sha256': sha(artifacts / 'embeddings.npy')}
        version = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        write(artifacts / 'manifest.json', {**identity, 'collection': 'hotpot_' + version,
              'documents': len(corpus), 'vectors': len(chunks), 'dimension': vectors.shape[1],
              'max_observed_tokens': max(lengths), 'truncations': 0, 'hardware': hardware,
              'embedding_seconds': time.perf_counter() - start})
        print((artifacts / 'manifest.json').read_text())
        return
    manifest = json.loads((artifacts / 'manifest.json').read_bytes())
    embedding_keys = ('model', 'revision', 'dimension', 'max_tokens', 'batch_size', 'seed', 'chunking')
    if manifest['corpus_sha256'] != fingerprint or any(manifest['config'][k] != config[k] for k in embedding_keys):
        raise ValueError('Incompatible embedding artifact configuration')
    identity = {key: manifest[key] for key in ('corpus_sha256', 'config', 'chunks_sha256', 'vectors_sha256')}
    expected_collection = 'hotpot_' + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if manifest['collection'] != expected_collection:
        raise ValueError('Collection identity does not match embedding artifacts')
    for name, key in [('chunks.json', 'chunks_sha256'), ('embeddings.npy', 'vectors_sha256')]:
        if sha(artifacts / name) != manifest[key]:
            raise ValueError('Embedding artifact corruption')
    chunks = json.loads((artifacts / 'chunks.json').read_bytes())
    client = QdrantClient(url=args.url, timeout=120)
    if args.command == 'index':
        start = time.perf_counter()
        vectors = np.load(artifacts / 'embeddings.npy', allow_pickle=False)
        index(client, manifest['collection'], chunks, vectors, config['dimension'])
        count = client.count(manifest['collection'], exact=True).count
        # Second real indexing pass verifies idempotency.
        index(client, manifest['collection'], chunks, vectors, config['dimension'])
        deadline = time.monotonic() + 180
        while client.get_collection(manifest['collection']).status != 'green':
            if time.monotonic() > deadline:
                raise RuntimeError('Qdrant collection did not become healthy after indexing')
            time.sleep(1)
        collection_info = client.get_collection(manifest['collection'])
        write(ROOT / 'reports/phase2_index.json', {'collection': manifest['collection'], 'documents': manifest['documents'],
              'collection_status': collection_info.status,
              'hnsw_indexed_vectors': collection_info.indexed_vectors_count or 0,
              'points': count, 'seconds_including_idempotency_pass': time.perf_counter() - start,
              'idempotency_verified': True, 'manifest': manifest})
        print('Indexed and verified', count, 'points')
        return
    if not client.collection_exists(manifest['collection']):
        raise ValueError('Expected versioned collection is absent; run index')
    encoder, hardware = load_encoder(config)
    retrievers = {mode: Retriever(chunks, encoder, client, manifest['collection'], config, mode)
                  for mode in ('dense', 'hybrid')}
    if args.command == 'search':
        selected_path = ROOT / 'configs/selected_retriever.json'
        selected = json.loads(selected_path.read_bytes()) if selected_path.exists() else {}
        if args.mode is None and selected and selected['collection'] != manifest['collection']:
            raise ValueError('Selected shared retriever does not match current index')
        print(json.dumps(retrievers[args.mode or selected.get('mode', 'dense')].search(
            args.query, args.top_k if args.top_k is not None else selected.get('top_k', 8)), indent=2))
        return
    dev_path = ROOT / 'data/processed/development.json'
    if sha(dev_path) != summary['fingerprints']['development.json']:
        raise ValueError('Development split fingerprint changed')
    questions = json.loads(dev_path.read_bytes())
    # Fixed warmup, then interleaved order to reduce thermal/order bias. No question labels go to retrievers.
    for retriever in retrievers.values():
        for q in questions[:3]:
            retriever.search(q['question'], 10)
    rows, examples = [], {}
    for q_index, q in enumerate(questions):
        modes = list(retrievers) if q_index % 2 == 0 else list(reversed(retrievers))
        for mode in modes:
            r = retrievers[mode]
            results = r.search(q['question'], 10)
            if q_index == 0:
                examples[mode] = results[:3]
            relevant = {fact['document_id'] for fact in q['supporting_facts']}
            for k in (3, 5, 8, 10):
                rows.append({'question_id': q['question_id'], 'type': q['type'], 'mode': mode, 'k': k,
                             'latency_ms': r.last_latency_ms,
                             **metrics([d['document_id'] for d in results], relevant, k)})
    aggregate = []
    for mode in retrievers:
        for k in (3, 5, 8, 10):
            for slice_name in ('all', 'bridge', 'comparison'):
                selected = [r for r in rows if r['mode'] == mode and r['k'] == k and
                            (slice_name == 'all' or r['type'] == slice_name)]
                aggregate.append({'mode': mode, 'k': k, 'slice': slice_name, 'n': len(selected),
                    **{m: float(np.mean([r[m] for r in selected])) for m in ('recall', 'precision', 'mrr', 'all_support_hit')},
                    'mean_latency_ms': float(np.mean([r['latency_ms'] for r in selected])),
                    'median_latency_ms': float(np.median([r['latency_ms'] for r in selected])),
                    'p95_latency_ms': float(np.percentile([r['latency_ms'] for r in selected], 95))})
    write(ROOT / 'reports/phase2_evaluation.json', {'aggregate': aggregate, 'per_question': rows,
          'dataset_sha256': summary['fingerprints']['dataset_sha256'],
          'development_sha256': summary['fingerprints']['development.json'],
          'config': config, 'manifest': manifest, 'hardware': hardware, 'examples': examples,
          'example_query': questions[0]['question'],
          'conditions': '3 warmups per mode; one top-10 search per question/mode; prefixes scored at each K; alternating mode order; no answer/type/support inputs'})


if __name__ == '__main__':
    main()
