"""Opt-in: the real agent loop against Ollama and the populated Qdrant collection."""
import os
from pathlib import Path
import sys

import pytest

pytestmark = pytest.mark.skipif(os.environ.get('O2_INTEGRATION') != '1',
                                reason='Set O2_INTEGRATION=1 with Ollama and Qdrant running')
sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))


@pytest.fixture(scope='module')
def built():
    import agentic_rag as cli
    return cli.build()


def test_both_variants_share_one_retriever_and_model(built):
    runners, _, config, shared, retrieval = built
    a, b = runners['A'], runners['B']
    assert a.retriever is b.tool.retriever and a.top_k == b.tool.top_k == retrieval['top_k'] == 8
    assert a.llm.config == b.llm.config == shared['llm'] and a.config is b.shared
    assert config['limits']['max_search_calls'] == 3 and config['limits']['max_llm_calls'] == 4


def test_real_agent_respects_limits_and_grounding(built):
    agent = built[0]['B']
    for question in ('Who directed the film Jaws?', 'Who is older, Christopher Nolan or Stanley Kubrick?'):
        r = agent.answer(question, 'smoke')
        assert r['status'] in ('answered', 'refused', 'invalid_output'), r
        assert 1 <= r['retrieval_calls'] <= 3 and 2 <= r['llm_calls'] <= 4
        assert r['token_source'] == 'ollama' and r['total_tokens'] == r['trajectory'][-1]['cumulative_tokens']
        assert all(s['input_tokens'] <= s['estimated_input_tokens'] for s in r['trajectory'])
        visible = {d['document_id'] for d in r['trajectory'][-1]['visible_evidence']}
        assert set(r['cited_document_ids']) <= visible <= set(r['retrieved_document_ids'])
