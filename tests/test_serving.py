import copy
import hashlib
import json
import threading
import time

import pytest
from fastapi.testclient import TestClient
from filelock import Timeout
from rag_data.serving import (Question, Store, Service, create_app, assign, fingerprint,
                              Conflict, IntegrityError, failure)

P = dict(experiment_id='test', salt='test_seed42', pipeline_fingerprint='pipeline',
         model_digest='model', dataset_fingerprint='dataset', cache_schema_version=1)


def q(request='r', user='u', question='Who directed Jaws?', question_id='jaws'):
    return Question(request_id=request, user_id=user, question_id=question_id, question=question)


def result(question='Who directed Jaws?', status='answered'):
    return {**failure(question, status, None, 10), 'answer': 'Steven Spielberg' if status == 'answered' else '',
            'citations': ['D1'] if status == 'answered' else [], 'input_tokens': 100, 'output_tokens': 10,
            'total_tokens': 110, 'llm_calls': 1, 'retrieval_calls': 1}


@pytest.fixture
def service(tmp_path):
    calls = []
    def execute(*args):
        calls.append(args)
        return result(args[1])
    s = Service(Store(tmp_path / 'events.db', P), execute)
    s.calls = calls
    yield s
    s.store.close()


def test_assignment_exact_and_distribution():
    values = [assign(str(i), 'o2_rag_ab_v1', 'o2_rag_ab_v1_seed42') for i in range(10000)]
    assert 4800 < values.count('A') < 5200
    for i in range(100):
        digest = hashlib.sha256(f'o2_rag_ab_v1|o2_rag_ab_v1_seed42|{i}'.encode()).digest()
        assert values[i] == ('A' if int.from_bytes(digest[:8], 'big') < 2**63 else 'B')
    assert any(assign(str(i), 'other', 'salt') != values[i] for i in range(100))


def test_api_contract_and_ground_truth_isolation(service):
    with TestClient(create_app(service)) as client:
        assert client.get('/health').status_code == 200
        assert client.get('/ready').status_code == 200
        assert client.get('/experiment').json()['assignment_version'] == 'sha256_u64_v1'
        for extra in ('answer', 'type', 'variant', 'supporting_facts'):
            assert client.post('/questions', json={**q().model_dump(), extra: 'forbidden'}).status_code == 422
        for value in ('', ' ', 42, None):
            assert client.post('/questions', json={**q().model_dump(), 'question': value}).status_code == 422
        answer = client.post('/questions', json=q().model_dump()).json()
        assert answer['status'] == 'answered' and answer['total_tokens'] == 110
        assert service.calls == [(answer['variant'], q().question, q().question_id)]


def test_cache_original_metrics_duplicate_and_restart(service):
    first = service.answer(q())
    duplicate = service.answer(q())
    replay = service.answer(q('replay'))
    assert not first['cache_hit'] and duplicate['duplicate_delivery'] and replay['cache_hit']
    assert replay['total_tokens'] == replay['llm_calls'] == replay['retrieval_calls'] == 0
    assert replay['original'] == duplicate['original'] == first['original']
    assert len(service.calls) == 1
    path = service.store.path
    service.store.close()
    replacement = Store(path, P)
    try:
        s = Service(replacement, lambda *args: pytest.fail('unexpected inference'))
        assert s.answer(q('after_restart'))['original'] == first['original']
        assert s.answer(q())['variant'] == first['variant']
    finally:
        replacement.close()


def test_cache_identity_and_incompatible_duplicate(service):
    first = service.answer(q())
    other_user = next(str(i) for i in range(100) if assign(str(i), 'test', 'test_seed42') != first['variant'])
    assert not service.answer(q('other_arm', user=other_user))['cache_hit']
    assert not service.answer(q('content', question='Who directed Jaws 2?'))['cache_hit']
    with pytest.raises(Conflict):
        service.answer(q(question='modified'))
    for field in ('model_digest', 'dataset_fingerprint', 'pipeline_fingerprint', 'cache_schema_version'):
        different = Store(service.store.path.with_name(field + '.db'), {**P, field: 'different'})
        try:
            assert different.cache_key(q(), 'A') != service.store.cache_key(q(), 'A')
        finally:
            different.close()


def test_failure_tombstone(service):
    def broken(*args):
        raise RuntimeError('backend unavailable')
    service.execute = broken
    first = service.answer(q())
    assert first['status'] == 'service_error' and first['total_tokens'] is None
    service.execute = lambda *args: pytest.fail('failed request retried')
    assert service.answer(q('retry'))['original'] == first['original']
    with service.store.db() as db:
        assert db.execute('SELECT COUNT(*) FROM requests').fetchone()[0] == 2
        assert db.execute('SELECT COUNT(*) FROM deliveries').fetchone()[0] == 2


def test_deadline_late_worker_cannot_modify_state(service):
    finished = threading.Event()
    def slow(*args):
        time.sleep(.12)
        finished.set()
        return result()
    service.execute, service.deadline_seconds = slow, .02
    answer = service.answer(q())
    assert answer['status'] == 'timeout' and answer['total_tokens'] is None
    frozen = copy.deepcopy(answer)
    assert finished.wait(1)
    assert answer == frozen
    assert service.answer(q('replay'))['original'] == frozen['original']
    assert service.answer(q('next', question_id='new'))['status'] == 'service_error'
    with TestClient(create_app(service)) as client:
        assert client.get('/ready').status_code == 503


def test_unavailable_readiness(service):
    service.ready = lambda: False
    with TestClient(create_app(service)) as client:
        assert client.get('/health').status_code == 200
        assert client.get('/ready').status_code == 503


def test_assignment_precedes_execution_and_process_lease(service):
    with pytest.raises(Timeout):
        Store(service.store.path, P)
    def execute(*args):
        with service.store.db() as db:
            assert db.execute('SELECT response FROM requests').fetchone() == (None,)
        return result()
    service.execute = execute
    assert service.answer(q())['status'] == 'answered'


def test_interrupted_request_never_reexecuted(tmp_path):
    path = tmp_path / 'events.db'
    store = Store(path, P)
    store.begin(q(), assign('u', 'test', 'test_seed42'))
    store.close()
    store = Store(path, P)
    try:
        s = Service(store, lambda *args: pytest.fail('lost in-flight inference retried'))
        assert s.answer(q())['status'] == 'interrupted'
        assert s.answer(q('new_delivery'))['status'] == 'interrupted'
    finally:
        store.close()


def test_corrupt_cache_rejected(service):
    service.answer(q())
    with service.store.db() as db:
        db.execute("UPDATE cache SET result='{}'")
    with pytest.raises(IntegrityError):
        service.answer(q('corrupt'))


def test_pending_duplicate_and_concurrent_cache_conflict(service):
    variant = assign('u', 'test', 'test_seed42')
    service.store.begin(q(), variant)
    with pytest.raises(Conflict):
        service.answer(q())
    with pytest.raises(Conflict):
        service.answer(q('new'))


@pytest.mark.parametrize('bad', [None, {}, {'status': 'answered', 'answer': 42},
                                  {**result(), 'total_tokens': -1}, {**result(), 'citations': 'D1'}])
def test_malformed_backend_is_durable_failure(service, bad):
    service.execute = lambda *args: bad
    first = service.answer(q())
    assert first['status'] == 'service_error'
    assert service.answer(q('replay'))['original'] == first['original']
