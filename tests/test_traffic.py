"""Synthetic fixtures only: final candidate content is never needed for unit tests."""
import copy
import json
from pathlib import Path
import sys

import pytest
from rag_data.serving import Question, Store, Service, IntegrityError, fingerprint, failure
from rag_data.traffic import manifest, validate_manifest, integrity, analyze, operational_abort, summarize

P = dict(experiment_id='o2_rag_ab_v1', salt='o2_rag_ab_v1_seed42', pipeline_fingerprint='pipeline',
         model_digest='model', dataset_fingerprint='dataset')


@pytest.fixture
def candidates():
    return [dict(question_id=f'fixture-{i:04d}', question=f'Hand-written fixture {i}?',
                 answer='yes', type='bridge' if i < 3196 else 'comparison',
                 supporting_facts=[dict(document_id='d1', sentence_index=0)]) for i in range(4000)]


def test_sampling_reproducible_unique_independent_of_labels(candidates):
    frozen = manifest(candidates, [], P, 'commit')
    assert frozen == manifest(list(reversed(candidates)), [], P, 'commit')
    changed = copy.deepcopy(candidates)
    changed[0]['type'], changed[-1]['type'] = changed[-1]['type'], changed[0]['type']
    for row in changed:
        row['answer'] = 'do not leak'
    assert frozen == manifest(changed, [], P, 'commit')
    for field in ('request_id', 'user_id', 'question_id'):
        assert len({r[field] for r in frozen['requests']}) == 4000
    assert all(set(r) == {'request_id', 'user_id', 'question_id', 'question', 'variant'} for r in frozen['requests'])


@pytest.mark.parametrize('corruption', ['overlap', 'duplicate', 'count', 'type', 'question', 'provenance'])
def test_manifest_rejects_incompatible_inputs(candidates, corruption):
    frozen = manifest(candidates, [], P, 'commit')
    excluded = []
    if corruption == 'overlap':
        excluded = [candidates[0]['question_id']]
    elif corruption == 'duplicate':
        candidates[1]['question_id'] = candidates[0]['question_id']
    elif corruption == 'count':
        candidates.pop()
    elif corruption == 'type':
        candidates[0]['type'] = 'comparison'
    elif corruption == 'question':
        candidates[0]['question'] = 'modified question'
    else:
        frozen['provenance']['model_digest'] = 'different'
    with pytest.raises(ValueError):
        validate_manifest(frozen, candidates, excluded, P, 'commit')


def test_manifest_registration_and_inflight_recovery(tmp_path, candidates):
    frozen = manifest(candidates, [], P, 'commit')
    path = tmp_path / 'events.db'
    store = Store(path, P)
    store.register_manifest(frozen)
    store.register_manifest(frozen)  # Idempotent registration, no exposures.
    first = frozen['requests'][0]
    q = Question.model_validate({k:first[k] for k in Question.model_fields})
    store.begin(q, first['variant'])
    store.close()
    store = Store(path, P)
    try:
        answer = Service(store, lambda *a: pytest.fail('completed exposure repeated')).answer(q)
        assert answer['primary'] and answer['status'] == 'interrupted' and answer['total_tokens'] == 0
        assert answer['original']['total_tokens'] is None
        changed = copy.deepcopy(frozen)
        changed['requests'][0]['question'] = 'changed'
        changed['manifest_hash'] = fingerprint({k:v for k,v in changed.items() if k != 'manifest_hash'})
        with pytest.raises(IntegrityError):
            store.register_manifest(changed)
        with store.db() as db:
            assert db.execute('SELECT COUNT(*) FROM requests WHERE primary_unit=1').fetchone()[0] == 1
    finally:
        store.close()


def observations(frozen):
    result = []
    for row in frozen['requests']:
        original = {**failure(row['question'], 'answered', None, 100.0), 'answer':'yes',
                    'citations':['D1'], 'cited_document_ids':['d1'], 'retrieved_document_ids':['d1'],
                    'supplied_documents':[dict(document_id='d1', sentence_indices=[0])],
                    'input_tokens':90, 'output_tokens':10, 'total_tokens':100, 'llm_calls':1, 'retrieval_calls':1}
        result.append({**row, 'original':original, 'pipeline_fingerprint':'pipeline',
                      'status':'answered', 'cache_hit':False, 'primary':True})
    return result


def test_failure_accounting_satisfaction_and_replay_cost_isolation(candidates):
    frozen = manifest(candidates, [], P, 'commit')
    records = observations(frozen)
    records[0]['original'] = failure(records[0]['question'], 'timeout', 'timed out', 300000.0)
    records[0]['status'] = 'timeout'
    # Actual replay/delivery counters must never replace original observation costs.
    records[1].update(total_tokens=0, llm_calls=0, end_to_end_latency_ms=.1)
    rows, metrics = analyze(records, candidates)
    overall = metrics['all']['all']
    assert overall['assigned'] == overall['completed'] == 4000
    assert overall['resolved'] == 3999 and overall['resolution_rate'] == 3999/4000
    assert not rows[0]['resolved'] and rows[1]['resolved']
    assert rows[1]['total_tokens'] == 100 and rows[1]['end_to_end_latency_ms'] == 100
    assert overall['tokens_are_lower_bound'] and overall['token_telemetry_n'] == 3999
    assert overall['mean_total_tokens'] is None and overall['total_tokens'] == 399900
    assert metrics['all']['bridge']['assigned'] == 3196
    assert metrics['all']['comparison']['assigned'] == 804


@pytest.mark.parametrize('corruption', ['missing', 'duplicate', 'variant', 'pipeline', 'cache'])
def test_integrity_rejects_invalid_observations(candidates, corruption):
    frozen = manifest(candidates, [], P, 'commit')
    records = observations(frozen)
    if corruption == 'missing':
        records.pop()
    elif corruption == 'duplicate':
        records[-1] = records[0]
    elif corruption == 'cache':
        records[0]['cache_hit'] = True
    else:
        records[0]['variant' if corruption == 'variant' else 'pipeline_fingerprint'] = 'wrong'
    with pytest.raises(ValueError):
        integrity(frozen, records)


def test_integrity_only_srm_no_outcome_tests(candidates):
    frozen = manifest(candidates, [], P, 'commit')
    audit = integrity(frozen, observations(frozen))
    assert audit['all_completed'] and audit['n'] == 4000
    assert not audit['final_outcome_significance_tests_executed']
    assert audit['srm_alpha'] == .001


def test_approved_operational_abort_boundaries():
    healthy = [dict(variant='A',status='answered') for _ in range(94)]
    bad = [dict(variant='A',status='timeout') for _ in range(6)]
    assert operational_abort(healthy+bad[:5], 2**30, 3*2**30) is None
    assert operational_abort(healthy+bad, 2**30, 3*2**30) == 'approved_operational_error_rate_abort'
    assert operational_abort([], 511*2**20, 3*2**30, 59) is None
    assert operational_abort([], 511*2**20, 3*2**30, 60) == 'approved_resource_abort'
    assert operational_abort([], 2**30, 2*2**30-1) == 'approved_resource_abort'


def test_partial_token_counts_remain_lower_bounds():
    row = dict(status='answered',resolved=True,em=1,f1=1,total_tokens=100,input_tokens=90,
               output_tokens=10,token_source='partial',retrieval_calls=1,llm_calls=2,end_to_end_latency_ms=100)
    metric = summarize([row])
    assert metric['tokens_are_lower_bound'] and metric['complete_token_telemetry_n'] == 0
    assert metric['total_tokens'] == 100 and metric['mean_total_tokens'] is None
    assert metric['input_tokens']['lower_bound']


def test_atomic_checkpoint_and_safe_resume_without_http_repeat(tmp_path, monkeypatch, candidates):
    sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
    import final_experiment as runner
    target = tmp_path / 'checkpoint.json'
    runner.save(target, {'completed':['a']})
    runner.save(target, {'completed':['a','b']})
    assert json.loads(target.read_bytes()) == {'completed':['a','b']}
    assert not target.with_suffix('.json.tmp').exists()
    frozen = manifest(candidates, [], P, 'commit')
    records = observations(frozen)
    # 4000 already persisted results: run must only reconcile, with no POST.
    for record in records:
        runner.save(tmp_path/'responses'/(record['request_id']+'.json'), record)
    monkeypatch.setattr(runner, 'DIRECTORY', tmp_path)
    monkeypatch.setattr(runner, 'load_frozen', lambda: (frozen, {'provenance':P}, candidates))
    monkeypatch.setattr(runner, 'dependencies', lambda: True)
    monkeypatch.setattr(runner, 'json_get', lambda url: {'serving_fingerprint':fingerprint(P), 'status':'ready'})
    monkeypatch.setattr(runner, 'resource', lambda: {'ram_available_bytes':2**30,'disk_free_bytes':3*2**30})
    by_id = {r['request_id']:r for r in records}
    monkeypatch.setattr(runner, 'durable_result', lambda row: by_id[row['request_id']])
    monkeypatch.setattr(runner, 'post', lambda body: pytest.fail('completed model request repeated'))
    runner.run()
    assert json.loads((tmp_path/'complete.json').read_bytes())['n'] == 4000
