"""Opt-in tests against the actual populated Docker Qdrant collection."""
import importlib.util
import json
import os
from pathlib import Path
import pytest
from qdrant_client import QdrantClient
from rag_data.retrieval import Retriever, validate_vectors
import numpy as np

pytestmark = pytest.mark.skipif(os.environ.get('O2_INTEGRATION') != '1',
                                reason='Set O2_INTEGRATION=1 after embedding/indexing')


@pytest.fixture(scope='module')
def runtime():
    root = Path(__file__).parents[1]
    spec = importlib.util.spec_from_file_location('pipeline', root / 'scripts/retrieval_pipeline.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = json.loads((root / 'configs/retrieval.json').read_bytes())
    manifest = json.loads((root / 'artifacts/retrieval/manifest.json').read_bytes())
    chunks = json.loads((root / 'artifacts/retrieval/chunks.json').read_bytes())
    encoder, _ = module.load_encoder(config)
    client = QdrantClient(url='http://127.0.0.1:6333', timeout=120)
    return root, config, manifest, chunks, encoder, client


def test_real_vectors_and_coverage(runtime):
    root, config, manifest, chunks, encoder, client = runtime
    assert client.count(manifest['collection'], exact=True).count == len(chunks) == manifest['vectors']
    assert len({c['document_id'] for c in chunks}) == manifest['documents'] == 39369
    vectors = np.load(root / 'artifacts/retrieval/embeddings.npy', allow_pickle=False)
    validate_vectors(vectors, len(chunks), config['dimension'])
    validate_vectors(encoder.encode(['test question'], normalize_embeddings=True), 1, config['dimension'])


@pytest.mark.parametrize('mode', ['dense', 'hybrid'])
def test_real_global_retrieval(runtime, mode):
    _, config, manifest, chunks, encoder, client = runtime
    r = Retriever(chunks, encoder, client, manifest['collection'], config, mode)
    results = r.search('Who directed the film Jaws?', 8)
    assert len(results) == 8
    assert len({d['document_id'] for d in results}) == 8
    assert all(d['document_id'] in r.documents for d in results)
    assert r.last_latency_ms > 0
    assert [d['rank'] for d in results] == list(range(1, 9))
