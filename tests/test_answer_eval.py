import pytest
from rag_data.answer_eval import exact_match, f1, normalize, score, summarize_slices

FACTS = [{'document_id': 'a', 'sentence_index': 0}, {'document_id': 'b', 'sentence_index': 1}]


def question(kind='bridge', gold='The Apple Gang'):
    return {'question_id': 'q', 'type': kind, 'answer': gold, 'supporting_facts': FACTS}


def row(status='answered', answer='Apple Gang', retrieved=('a', 'b'), supplied=(('a', [0]), ('b', [0, 1])), **extra):
    return {'status': status, 'answer': answer, 'error': None, 'retrieved_document_ids': list(retrieved),
            'supplied_documents': [{'document_id': d, 'sentence_indices': s} for d, s in supplied],
            'cited_document_ids': ['a', 'b'], 'input_tokens': 10, 'output_tokens': 2, 'total_tokens': 12,
            'retrieval_calls': 1, 'llm_calls': 1, 'retrieval_latency_ms': 1., 'generation_latency_ms': 2.,
            'end_to_end_latency_ms': 3., **extra}


def test_normalization_em_and_f1():
    assert normalize('The  Apple, Gang!') == 'apple gang'
    assert exact_match('the U.S.', 'US') == 1 and exact_match('x', 'y') == 0
    assert f1('Barack Obama', 'Barack Hussein Obama') == pytest.approx(0.8)
    assert f1('x', 'y') == 0 and f1('', 'y') == 0
    assert f1('yes it is', 'yes') == 0 and f1('Yes.', 'yes') == 1


@pytest.mark.parametrize('answer, gold, resolved', [
    ('Apple Gang', 'The Apple Gang', True), ('Barack Obama', 'Barack Hussein Obama', True),
    ('Obama', 'Barack Obama', False)])
def test_resolution(answer, gold, resolved):
    assert score(row(answer=answer), question(gold=gold))['resolved'] is resolved


@pytest.mark.parametrize('status', ['refused', 'invalid_output', 'timeout', 'llm_error', 'retrieval_error'])
def test_non_answers_are_unresolved(status):
    s = score(row(status=status), question())
    assert (s['em'], s['f1'], s['resolved']) == (0, 0, False)


@pytest.mark.parametrize('changes, expected', [
    ({'answer': 'Apple Gang'}, 'success'), ({}, 'generation_failure'),
    ({'status': 'refused'}, 'generation_failure'), ({'status': 'timeout'}, 'operational_failure'),
    ({'retrieved': ('a',), 'supplied': (('a', [0]),)}, 'retrieval_failure'),
    ({'supplied': (('a', [0]),)}, 'context_construction_failure'),
    ({'supplied': (('a', [0]), ('b', [0]))}, 'context_construction_failure')])
def test_attribution(changes, expected):
    assert score(row(**{'answer': 'wrong', **changes}), question())['attribution'] == expected


def test_summary_slices():
    rows = [score(row(), question()), score(row(status='refused'), question('comparison')),
            score(row(status='invalid_output', error='citation_not_supplied'), question()),
            score(row(status='timeout', total_tokens=None), question())]
    s = summarize_slices(rows)
    assert (s['all']['n'], s['bridge']['n'], s['comparison']['n']) == (4, 3, 1)
    assert s['all']['resolution_rate'] == s['all']['refusal_rate'] == s['all']['error_rate'] == 0.25
    assert s['all']['citation_validity'] == 0.5 and s['all']['citation_error_count'] == 1
    assert s['all']['token_reported_n'] == 3 and s['all']['llm_calls'] == 4
    assert s['all']['end_to_end_latency_ms'] == {'mean': 3., 'median': 3., 'p95': 3.}
    assert s['comparison']['citation_validity'] is None
