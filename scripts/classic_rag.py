"""Phase 3 CLI for Variant A. Evaluation opens only the 50 development questions."""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from rag_data.answer_eval import F1_THRESHOLD, score, summarize_slices
from rag_data.classic import ClassicRAG, LLMError, OllamaClient
from rag_data.retrieval import Retriever, sha
from retrieval_pipeline import load_encoder, write

# Not a dataset question; used for smoke tests and warmup only.
WARMUP = 'Who directed the film Jaws?'


def read(path):
    return json.loads((ROOT / path).read_bytes())


def load_retriever(mode=None):
    """Load the Phase 2 selected retriever unchanged; mode='dense' is the retained alternative."""
    from qdrant_client import QdrantClient
    selected, manifest = read('configs/selected_retriever.json'), read('artifacts/retrieval/manifest.json')
    if selected['collection'] != manifest['collection']:
        raise ValueError('Selected shared retriever does not match the embedding artifacts')
    if sha(ROOT / 'artifacts/retrieval/chunks.json') != manifest['chunks_sha256']:
        raise ValueError('Chunk artifact corruption')
    client = QdrantClient(url='http://127.0.0.1:6333', timeout=120)
    if client.count(manifest['collection'], exact=True).count != manifest['vectors']:
        raise ValueError('Incomplete Qdrant collection; run retrieval_pipeline.py index')
    encoder, hardware = load_encoder(selected['config'])
    mode = mode or selected['mode']
    retriever = Retriever(read('artifacts/retrieval/chunks.json'), encoder, client, manifest['collection'],
                          selected['config'], mode)
    return retriever, {'mode': mode, 'top_k': selected['top_k'], 'collection': manifest['collection'],
                       'encoder_hardware': hardware}


def load_tokenizer(config):
    from transformers import AutoTokenizer
    llm = config['llm']
    if not llm['tokenizer_revision']:
        raise ValueError('Pin llm.tokenizer_revision in configs/classic_rag.json first')
    tokenizer = AutoTokenizer.from_pretrained(llm['tokenizer'], revision=llm['tokenizer_revision'])
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False))


def describe_llm(client, config):
    """Exact installed model identity; refuses a digest that differs from the pinned one."""
    name = config['llm']['model']
    entry = next((m for m in client.request('/api/tags')['models'] if m['name'] == name), None)
    if entry is None:
        raise LLMError(f'Model {name} is not installed; run: ollama pull {name}')
    pinned = config['llm']['expected_digest']
    if pinned and entry['digest'] != pinned:
        raise ValueError('Installed model digest differs from the pinned digest')
    loaded = next((m for m in client.request('/api/ps')['models'] if m['name'] == name), {})
    return {'runtime': 'ollama', 'runtime_version': client.request('/api/version')['version'], 'model': name,
            'digest': entry['digest'], 'digest_pinned': bool(pinned), 'size_bytes': entry['size'],
            'details': entry['details'], 'capabilities': client.request('/api/show', {'model': name}).get('capabilities'),
            'loaded_bytes': loaded.get('size'), 'loaded_vram_bytes': loaded.get('size_vram'),
            'parameters': {k: config['llm'][k] for k in ('context_window', 'max_output_tokens', 'temperature',
                                                         'seed', 'timeout_seconds')}}


def build(mode=None):
    config = read('configs/classic_rag.json')
    prompt = read(config['prompt_file'])
    client = OllamaClient(config['llm'])
    describe_llm(client, config)  # Fail fast before the slower retriever load.
    count = load_tokenizer(config)
    retriever, retrieval = load_retriever(mode)
    return ClassicRAG(retriever, client, prompt, config, count, retrieval['top_k']), client, config, retrieval


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['smoke', 'ask', 'evaluate'])
    parser.add_argument('--question')
    parser.add_argument('--mode', choices=['dense', 'hybrid'])
    args = parser.parse_args()
    rag, client, config, retrieval = build(args.mode)
    if args.command == 'ask':
        print(json.dumps(rag.answer(args.question), indent=2, ensure_ascii=False))
        return
    warmups = [rag.answer(WARMUP) for _ in range(3)]
    if any(r['status'] != 'answered' for r in warmups):
        raise RuntimeError(f"Smoke inference failed: {[(r['status'], r['error']) for r in warmups]}")
    llm = describe_llm(client, config)
    estimate = warmups[-1]['end_to_end_latency_ms'] * 50 / 1000
    print(f'Estimated runtime for 50 questions: {estimate:.0f} s')
    if args.command == 'smoke':
        print(json.dumps({'llm': llm, 'result': warmups[-1]}, indent=2, ensure_ascii=False))
        return
    summary = read('reports/dataset_summary.json')['fingerprints']
    if sha(ROOT / 'data/processed/development.json') != summary['development.json']:
        raise ValueError('Development split fingerprint changed')
    questions = read('data/processed/development.json')
    started, predictions = time.perf_counter(), []
    for number, q in enumerate(questions, 1):
        predictions.append(rag.answer(q['question']))  # Only the question text crosses into inference.
        print(f"{number}/{len(questions)} {predictions[-1]['status']}", flush=True)
    rows = [score(p, q) for p, q in zip(predictions, questions)]
    suffix = '' if args.mode is None else '_' + args.mode
    provenance = {'variant': config['variant'], 'config': config, 'prompt_sha256': sha(ROOT / config['prompt_file']),
                  'llm': llm, 'retrieval': retrieval, 'dataset_sha256': summary['dataset_sha256'],
                  'development_sha256': summary['development.json']}
    write(ROOT / f'reports/phase3_predictions{suffix}.json', {**provenance, 'predictions': [
        {'question_id': q['question_id'], **p} for p, q in zip(predictions, questions)]})
    write(ROOT / f'reports/phase3_evaluation{suffix}.json', {
        **provenance, 'resolution_rule': f'EM == 1 or F1 >= {F1_THRESHOLD}', 'estimated_seconds': estimate,
        'measured_seconds': time.perf_counter() - started,
        'conditions': '3 warmups on a non-dataset question; single sequential pass; no retries',
        'metrics': summarize_slices(rows), 'per_question': [
            {k: r[k] for k in ('question_id', 'type', 'question', 'gold_answer', 'answer', 'status', 'error', 'em',
                               'f1', 'resolved', 'attribution', 'citations', 'cites_all_gold_documents')}
            for r in rows]})
    print(json.dumps(summarize_slices(rows), indent=2))


if __name__ == '__main__':
    main()
