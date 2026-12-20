"""Evaluation identity, compatible resume and standalone request records."""
import copy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
from phase4_support import SOURCES, digest, resume_records, trajectory_summary
from agentic_rag import compare
from test_agentic import LLM, QUESTION, agent, final, search

IDENTITY = {'dataset_sha256': 'dataset', 'development_sha256': 'development',
            'model_digest': 'model', 'prompt_sha256': 'prompt', 'retriever_config': {'k': 8},
            'agent_config': {'max_calls': 4}, 'evaluator_version': 'v2', 'hardware': {'cpu': 'same'}}
QUESTIONS = [{'question_id': 'q', 'question': QUESTION}]


def record(identity=IDENTITY):
    result = agent(LLM(search('a'), final())).answer(QUESTION, 'q')
    return {'run_key': digest(identity), 'identity': identity, 'variant': 'B', 'question_id': 'q', 'result': result}


def test_resume_retains_successful_and_failed_results_without_inference(tmp_path):
    path = tmp_path / 'run.jsonl'
    r = record()
    r['result'].update(status='timeout', answer='', termination_reason='total_timeout')
    path.write_text(json.dumps(r) + '\n', encoding='utf-8')
    assert resume_records(path, IDENTITY, QUESTIONS) == {('B', 'q'): r['result']}


@pytest.mark.parametrize('field', list(IDENTITY))
def test_resume_rejects_each_incompatible_identity_component(tmp_path, field):
    path = tmp_path / 'run.jsonl'
    path.write_text(json.dumps(record()) + '\n', encoding='utf-8')
    changed = copy.deepcopy(IDENTITY)
    changed[field] = 'incompatible'
    with pytest.raises(ValueError, match='incompatible'):
        resume_records(path, changed, QUESTIONS)


def test_only_torn_tail_is_recoverable_and_its_bytes_are_preserved(tmp_path):
    path = tmp_path / 'run.jsonl'
    complete = (json.dumps(record()) + '\n').encode()
    torn = b'{"unfinished":'
    path.write_bytes(complete + torn)
    assert len(resume_records(path, IDENTITY, QUESTIONS)) == 1
    assert path.read_bytes() == complete
    assert next(tmp_path.glob('*.interrupted_*')).read_bytes() == torn
    path.write_bytes(torn + b'\n' + complete)
    with pytest.raises(ValueError, match='Corrupt'):
        resume_records(path, IDENTITY, QUESTIONS)


def test_resume_rejects_duplicate_and_unexpected_questions(tmp_path):
    path = tmp_path / 'run.jsonl'
    r = record()
    path.write_text((json.dumps(r) + '\n') * 2, encoding='utf-8')
    with pytest.raises(ValueError, match='duplicate'):
        resume_records(path, IDENTITY, QUESTIONS)
    r['question_id'] = 'pilot-is-not-allowed'
    path.write_text(json.dumps(r) + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='Unexpected'):
        resume_records(path, IDENTITY, QUESTIONS)


def test_summary_is_standalone_and_includes_failure_totals():
    r = agent(LLM(search('a'), final())).answer(QUESTION, 'q')
    summary = trajectory_summary(r, 'run')
    for field in ('answer', 'citations', 'status', 'termination_reason', 'retrieval_calls', 'llm_calls',
                  'input_tokens', 'output_tokens', 'total_tokens', 'trajectory', 'end_to_end_latency_ms'):
        assert summary[field] == r[field]
    assert summary['record_type'] == 'request_summary'
    assert summary['total_tokens'] == sum(s['input_tokens'] + s['output_tokens'] for s in summary['trajectory'])


def test_identity_hashes_evaluator_scoring_retriever_and_dependency_lock():
    assert {'scripts/agentic_rag.py', 'scripts/phase4_support.py', 'src/rag_data/answer_eval.py',
            'configs/retrieval.json', 'uv.lock'} <= set(SOURCES)


def test_comparison_rejects_misaligned_question_pairs():
    with pytest.raises(ValueError, match='matching ordered'):
        compare([{'question_id': 'a'}], [{'question_id': 'b'}])
