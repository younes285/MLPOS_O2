import importlib.util
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from qdrant_client import QdrantClient
from rag_data.retrieval import chunk_corpus, index, point_id, rrf, validate_vectors, Retriever, RetrievalError


def test_vectors_and_ids():
    validate_vectors(np.array([[1., 0.]]), 1, 2)
    for bad in (np.array([[float('nan'), 0]]), np.array([[0., 0.]]), np.ones((2, 2))):
        with pytest.raises(ValueError):
            validate_vectors(bad, 1, 2)
    assert point_id('a') == point_id('a') != point_id('b')


def test_rrf():
    fused = rrf([['a', 'b', 'a'], ['b', 'c']])
    assert [i for i, _ in fused] == ['b', 'a', 'c']
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)


class Tokenizer:
    def encode(self, text, **kwargs):
        return text.split() + ['CLS', 'SEP']


def test_chunking():
    corpus = [{'document_id': 'doc_a', 'titles': ['Title'], 'sentences': [
        {'index': 0, 'text': 'word ' * 20}, {'index': 1, 'text': 'Second sentence.'}]}]
    chunks = chunk_corpus(corpus, Tokenizer(), 10)
    assert chunks == chunk_corpus(corpus, Tokenizer(), 10)
    assert len(chunks) > 1
    assert all(len(Tokenizer().encode(c['text'])) <= 10 for c in chunks)
    assert {c['document_id'] for c in chunks} == {'doc_a'}
    assert {i for c in chunks for i in c['sentence_indices']} == {0, 1}


def test_index_and_retrieve():
    client = QdrantClient(':memory:')
    chunks = [{'chunk_id': 'a', 'document_id': 'doc_a', 'titles': ['Apple'], 'sentence_indices': [0], 'text': 'apple fruit'},
              {'chunk_id': 'b', 'document_id': 'doc_b', 'titles': ['Car'], 'sentence_indices': [0], 'text': 'car driving'},
              {'chunk_id': 'c', 'document_id': 'doc_c', 'titles': ['Other'], 'sentence_indices': [0], 'text': 'other unrelated'}]
    vectors = np.array([[1., 0.], [0., 1.], [-1., 0.]])
    index(client, 'test', chunks, vectors, 2)
    index(client, 'test', chunks, vectors, 2)
    assert client.count('test', exact=True).count == 3
    encoder = SimpleNamespace(encode=lambda *a, **k: np.array([[1., 0.]]))
    cfg = {'query_prefix': '', 'dimension': 2, 'dense_candidates': 3, 'bm25_candidates': 3, 'rrf_constant': 60}
    for mode in ('dense', 'hybrid'):
        retriever = Retriever(chunks, encoder, client, 'test', cfg, mode)
        result = retriever.search('apple', 2)
        assert result[0]['document_id'] == 'doc_a'
        assert [r['rank'] for r in result] == [1, 2]
        assert result[0]['score'] >= result[1]['score']
        assert set(result[0]) == {'document_id', 'title', 'titles', 'text', 'rank', 'score', 'metadata'}
        assert retriever.ids[int(np.argmax(retriever.bm25.get_scores(['apple'])))] == 'doc_a'
        for query, k in [('', 1), (' ', 1), (None, 1), ('apple', 0), ('apple', True)]:
            with pytest.raises(ValueError):
                retriever.search(query, k)
    with pytest.raises(ValueError):
        index(client, 'test', chunks, vectors, 3)
    client.delete_collection('test')
    with pytest.raises(RetrievalError):
        retriever.search('apple')


def test_metrics():
    spec = importlib.util.spec_from_file_location('pipeline', Path(__file__).parents[1] / 'scripts/retrieval_pipeline.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.metrics(['x', 'a', 'a', 'b'], {'a', 'b'}, 3)
    assert result == {'precision': 2 / 3, 'recall': 1., 'mrr': .5, 'all_support_hit': 1.}
    assert module.metrics([], {'a'}, 3)['mrr'] == 0


def test_empty_service_results():
    chunks = [{'chunk_id': str(i), 'document_id': str(i), 'titles': ['Title'],
               'sentence_indices': [0], 'text': word} for i, word in enumerate(['one', 'two', 'three'])]
    client = SimpleNamespace(query_points_groups=lambda **kwargs: SimpleNamespace(groups=[]))
    encoder = SimpleNamespace(encode=lambda *a, **k: np.array([[1., 0.]]))
    cfg = {'query_prefix': '', 'dimension': 2, 'dense_candidates': 3, 'bm25_candidates': 3, 'rrf_constant': 60}
    r = Retriever(chunks, encoder, client, 'test', cfg)
    assert r.search('absent') == []
    assert r.last_latency_ms >= 0


def test_phase1_fingerprints():
    import hashlib, json
    root = Path(__file__).parents[1]
    summary = json.loads((root / 'reports/dataset_summary.json').read_bytes())
    if not (root / 'data/processed/corpus.json').exists():
        pytest.skip('Requires restored Phase 1 data')
    for name, expected in summary['fingerprints'].items():
        if name == 'dataset_sha256':
            continue
        path = root / ('data/raw/validation-00000-of-00001.parquet' if name == 'raw_sha256' else 'data/processed/' + name)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
