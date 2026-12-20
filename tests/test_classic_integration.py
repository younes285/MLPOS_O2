"""Opt-in tests against real Ollama, and the full pipeline against populated Qdrant."""
import os
from pathlib import Path
import sys

import pytest

pytestmark = pytest.mark.skipif(os.environ.get('O2_INTEGRATION') != '1',
                                reason='Set O2_INTEGRATION=1 with Ollama and Qdrant running')
sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
DOCUMENT = {'document_id': 'doc_x', 'title': 'Jaws (film)', 'titles': ['Jaws (film)'],
            'text': 'Jaws (film)\nJaws is a 1975 American thriller film directed by Steven Spielberg.',
            'rank': 1, 'score': 1.0, 'metadata': {'sentence_indices': [0]}}


class FixedRetriever:
    def search(self, query, top_k):
        return [DOCUMENT]


def test_real_ollama_generation():
    import classic_rag as cli
    from rag_data.classic import ClassicRAG, OllamaClient
    config = cli.read('configs/classic_rag.json')
    client = OllamaClient(config['llm'])
    rag = ClassicRAG(FixedRetriever(), client, cli.read(config['prompt_file']), config, cli.load_tokenizer(config))
    r = rag.answer('Who directed the film Jaws?')
    assert r['status'] == 'answered', r
    assert 'Spielberg' in r['answer'] and r['cited_document_ids'] == ['doc_x']
    assert r['token_source'] == 'ollama' and r['output_tokens'] > 0
    # The budget estimate must never undercount what the model actually received.
    assert 0 < r['input_tokens'] <= r['estimated_input_tokens']
    assert cli.describe_llm(client, config)['digest_pinned']


def test_real_full_pipeline():
    import classic_rag as cli
    rag, *_ = cli.build()
    r = rag.answer('Who directed the film Jaws?')
    assert r['status'] in ('answered', 'refused'), r
    assert len(r['retrieved_document_ids']) == 8
    assert (r['retrieval_calls'], r['llm_calls']) == (1, 1)
    assert set(r['cited_document_ids']) <= {d['document_id'] for d in r['supplied_documents']}
