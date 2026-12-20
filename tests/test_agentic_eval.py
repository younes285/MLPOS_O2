from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
from agentic_rag import compare, coverage, trajectory_metrics  # noqa: E402


def step(action='search', status='ok', docs=()):
    tool = {'status': status, 'results': [{'document_id': d} for d in docs]} if action == 'search' else None
    return {'action': action, 'tool': tool}


def agent_row(resolved, searches, name='q', full=1.0, **extra):
    return {'question_id': name, 'status': 'answered', 'resolved': resolved, 'retrieval_calls': len(searches), 'agent_steps': len(searches) + 1,
            'trajectory': [step(docs=d) for d in searches] + [step('final_answer')], 'repeated_queries': 0,
            'invalid_actions': 0, 'search_limit_reached': len(searches) == 3, 'llm_limit_reached': False,
            'termination_reason': 'final_answer', 'gold_document_ids': ['a', 'b'], 'all_support_retrieved': full, **extra}


def test_coverage_separates_retrieved_from_visible():
    question = {'supporting_facts': [{'document_id': 'a'}, {'document_id': 'b'}, {'document_id': 'b'}]}
    row = {'retrieved_document_ids': ['a', 'b', 'x'], 'supplied_documents': [{'document_id': 'a'}]}
    assert coverage(row, question) == {'coverage_retrieved': 1.0, 'coverage_final_context': 0.5,
                                       'all_support_retrieved': 1.0, 'all_support_final_context': 0.0}


def test_trajectory_metrics():
    rows = [agent_row(True, [['a']]), agent_row(False, [['a'], ['b'], ['c']], repeated_queries=1, invalid_actions=1)]
    m = trajectory_metrics(rows)
    assert m['mean_agent_steps'] == 3 and m['successful_tool_call_rate'] == 1
    assert m['repeated_query_rate'] == pytest.approx(1 / 4) and m['invalid_action_rate'] == pytest.approx(1 / 6)
    assert m['search_limit_hit_rate'] == 0.5
    assert m['resolution_by_search_calls']['3'] == {'n': 1, 'resolved': 0, 'rate': 0}


def test_paired_comparison_and_recovered_evidence():
    a = [{'question_id': str(i), 'resolved': r, 'all_support_retrieved': s}
         for i, (r, s) in enumerate([(True, 1.0), (False, 0.0), (True, 1.0), (False, 0.0)])]
    b = [agent_row(True, [['a', 'b']]), agent_row(True, [['a'], ['b']]), agent_row(False, [['a'], ['x']], full=0.0),
         agent_row(False, [['a'], ['a']], full=0.0)]
    for i, row in enumerate(b):
        row['question_id'] = str(i)
    c = compare(a, b)
    assert c['outcomes'] == {'both_succeed': ['0'], 'a_fails_b_succeeds': ['1'], 'a_succeeds_b_fails': ['2'],
                             'both_fail': ['3']}
    assert (c['a_missing_evidence'], c['b_recovered_evidence'], c['b_recovered_and_resolved']) == (2, 1, 1)
    assert c['b_lost_evidence_a_had'] == 1
    assert (c['b_multi_search_questions'], c['b_extra_search_added_required_document']) == (3, 1)
