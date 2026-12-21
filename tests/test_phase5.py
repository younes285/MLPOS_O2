"""Pilot isolation, frozen provenance, paired metrics and real local MLflow logging."""
import copy
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
from mlflow_tracking import Tracker, numeric_metrics
from phase4_support import digest, resume_records
from pilot_support import (EVALUATOR_SOURCES, PILOT_FILE, PIPELINE_SOURCES, analyze, efficiency_delta,
                           load_pilot, verify_inputs)
from test_agentic import LLM, QUESTION, agent, final, search


def pilot_fixture(root):
    questions = [{'question_id': str(i), 'question': f'Question {i}',
                  'type': 'bridge' if i < 120 else 'comparison'} for i in range(150)]
    path = root / PILOT_FILE
    path.parent.mkdir(parents=True)
    data = json.dumps(questions).encode()
    path.write_bytes(data)
    (root / 'reports').mkdir()
    (root / 'reports/dataset_summary.json').write_text(json.dumps(
        {'fingerprints': {'pilot.json': hashlib.sha256(data).hexdigest()}}), encoding='utf-8')
    return {'pilot_file': PILOT_FILE}, questions


def test_pilot_only_access_and_exact_split_integrity(tmp_path, monkeypatch):
    config, expected = pilot_fixture(tmp_path)
    original = Path.read_bytes

    def read_guard(path):
        assert path.name not in ('candidate_pool.json', 'development.json')
        return original(path)

    monkeypatch.setattr(Path, 'read_bytes', read_guard)
    assert load_pilot(config, tmp_path) == expected
    for forbidden in ('data/processed/candidate_pool.json', 'data/processed/development.json', '../pilot.json'):
        with pytest.raises(ValueError, match='Only the frozen pilot'):
            load_pilot({'pilot_file': forbidden}, tmp_path)
    (tmp_path / PILOT_FILE).write_text('[]', encoding='utf-8')
    with pytest.raises(ValueError, match='fingerprint'):
        load_pilot(config, tmp_path)


def test_pilot_rejects_wrong_type_distribution_even_with_matching_hash(tmp_path):
    config, questions = pilot_fixture(tmp_path)
    questions[0]['type'] = 'comparison'
    data = json.dumps(questions).encode()
    (tmp_path / PILOT_FILE).write_bytes(data)
    (tmp_path / 'reports/dataset_summary.json').write_text(json.dumps(
        {'fingerprints': {'pilot.json': hashlib.sha256(data).hexdigest()}}), encoding='utf-8')
    with pytest.raises(ValueError, match='120 bridge'):
        load_pilot(config, tmp_path)


def test_freeze_fingerprints_configuration_and_evaluator_components():
    assert {'configs/classic_rag.json', 'configs/agentic_rag.json', 'src/rag_data/answer_eval.py'} <= set(PIPELINE_SOURCES)
    assert {'scripts/pilot_support.py', 'scripts/offline_evaluation.py', 'uv.lock'} <= set(EVALUATOR_SOURCES)
    freeze = {'model_digest': 'm', 'pipeline_sources': {'prompt': 'a'}, 'evaluator_version': 'v1'}
    original = digest(freeze)
    for key in freeze:
        changed = copy.deepcopy(freeze)
        changed[key] = 'changed'
        assert digest(changed) != original


@pytest.mark.requires_data
def test_input_verification_never_opens_candidate_questions(monkeypatch):
    original = Path.read_bytes

    def guard(path):
        assert path.name != 'candidate_pool.json'
        return original(path)

    monkeypatch.setattr(Path, 'read_bytes', guard)
    observed = verify_inputs()
    assert observed['candidate_content_opened'] is False
    assert 'pilot.json' in observed['checked_sha256']


@pytest.mark.requires_data
def test_configuration_freeze_rejects_changes_to_approved_pipelines(monkeypatch):
    import pilot_support as support
    from classic_rag import read
    e = read('reports/phase4_evaluation.json')
    config = read('configs/offline_evaluation.json')
    monkeypatch.setattr(support.subprocess, 'check_output', lambda *a, **k: b'unapproved pipeline')
    with pytest.raises(ValueError, match='Approved pipeline changed'):
        support.make_freeze(e['llm'], e['retrieval'], config)


@pytest.mark.requires_data
def test_freeze_accepts_approved_windows_checkout_with_git_lf_normalization():
    from classic_rag import read
    from pilot_support import make_freeze
    e = read('reports/phase4_evaluation.json')
    frozen = make_freeze(e['llm'], e['retrieval'], read('configs/offline_evaluation.json'))
    assert frozen['approved_pipeline_commit'].startswith('22f4e4e')
    assert frozen['pipeline_sources'] == {p: hashlib.sha256((Path(__file__).parents[1] / p).read_bytes()).hexdigest()
                                          for p in PIPELINE_SOURCES}


def test_resume_rejects_pilot_freeze_change(tmp_path):
    q = {'question_id': 'q', 'question': QUESTION}
    identity = {'split': 'pilot', 'pilot_sha256': 'p', 'pipeline_sources': {'a': '1'}, 'evaluator_version': 'v1'}
    result = agent(LLM(search('a'), final())).answer(QUESTION, 'q')
    path = tmp_path / 'requests.jsonl'
    path.write_text(json.dumps({'run_key': digest(identity), 'identity': identity, 'variant': 'B',
                               'question_id': 'q', 'result': result}) + '\n', encoding='utf-8')
    assert resume_records(path, identity, [q])[('B', 'q')]['answer'] == 'Cincinnati'
    changed = {**identity, 'split': 'development'}
    with pytest.raises(ValueError, match='incompatible'):
        resume_records(path, changed, [q])


def test_paired_metrics_keep_failures_and_calculate_resources():
    questions, done = [], {}
    for i, kind in enumerate(('bridge', 'comparison')):
        q = {'question_id': str(i), 'question': QUESTION, 'type': kind, 'answer': 'Cincinnati',
             'supporting_facts': [{'document_id': 'doc_a', 'sentence_index': 0}]}
        questions.append(q)
        for v in 'AB':
            r = agent(LLM(search('a'), final())).answer(QUESTION, str(i))
            if i == 1 and v == 'A':
                r.update(status='timeout', answer='', termination_reason='total_timeout')
            done[v, str(i)] = r
    rows, e = analyze(questions, done)
    assert e['metrics']['A']['all']['n'] == 2
    assert e['metrics']['A']['all']['resolution_rate'] == 0.5
    assert e['metrics']['B']['all']['resolution_rate'] == 1
    assert e['metrics']['A']['comparison']['error_rate'] == 1
    assert e['differences']['all']['additional_resolved'] == 1
    assert e['comparison']['all']['outcomes']['a_fails_b_succeeds'] == ['1']
    assert e['metrics']['B']['all']['tokens_per_resolved'] == 110
    assert len(e['phase6_inputs']['distributions']['B']['all']['total_tokens']['values']) == 2
    done['B', '1']['question'] = 'Wrong question'
    with pytest.raises(ValueError, match='question mismatch'):
        analyze(questions, done)


@pytest.mark.parametrize('a_resolved,b_resolved,expected', [(10, 12, 100), (10, 10, None), (10, 8, None)])
def test_incremental_tokens_only_divide_by_positive_extra_resolutions(a_resolved, b_resolved, expected):
    a = {'resolved': a_resolved, 'total_tokens': 100, 'resolution_rate': 0.5,
         'end_to_end_latency_ms': {'mean': 10}, 'mean_total_tokens': 5}
    b = {**a, 'resolved': b_resolved, 'total_tokens': 300}
    assert efficiency_delta(a, b)['additional_tokens_per_additional_resolved'] == expected


def test_real_sqlite_mlflow_logging_separates_experiments_and_is_idempotent(tmp_path):
    tracker = Tracker({'tracking_database': '.mlflow/mlflow.db', 'tracking_artifacts': '.mlflow/artifacts'}, tmp_path)
    artifact = tmp_path / 'predictions.json'
    artifact.write_text('[{"question_id":"q","answer":"x"}]', encoding='utf-8')
    params, metrics = {'variant': 'A', 'model_digest': 'fixed'}, {'all': {'f1': 0.5, 'n': 150, 'unknown': None}}
    pilot = tracker.log('O2_RAG_Pilot', 'test', 'A', params, metrics, [artifact])
    duplicate = tracker.log('O2_RAG_Pilot', 'test', 'A', params, metrics, [artifact])
    historical = tracker.log('O2_RAG_Development', 'history', 'A', params, metrics, [artifact], historical=True)
    assert pilot['run_id'] == duplicate['run_id'] and pilot['experiment_id'] != historical['experiment_id']
    run = tracker.client.get_run(pilot['run_id'])
    assert run.data.params['model_digest'] == 'fixed' and run.data.metrics['all.f1'] == 0.5
    assert run.data.tags['split'] == 'pilot' and run.info.status == 'FINISHED'
    assert tracker.client.get_run(historical['run_id']).data.tags['split'] == 'development'
    assert tracker.client.list_artifacts(pilot['run_id'], 'evaluation')[0].path == 'evaluation/predictions.json'
    with pytest.raises(ValueError, match='incompatible metrics'):
        tracker.log('O2_RAG_Pilot', 'test', 'A', params, {'all': {'f1': 0.8}}, [artifact])
    tracker.snapshot(tmp_path / 'snapshot')
    with sqlite3.connect(tmp_path / 'snapshot/mlflow.db') as db:
        assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
    assert numeric_metrics({'a': {'b': 1}, 'bad': float('nan'), 'missing': None}) == {'a.b': 1.0}
