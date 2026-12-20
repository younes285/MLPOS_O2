"""Preserve and validate an aborted final experiment. Never resumes or runs inference."""
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from rag_data.serving import Store, Question, canonical, fingerprint, assign
from rag_data.traffic import analyze, validate_manifest
from serve import read, provenance, sha
from final_experiment import candidate_inputs, evaluator_identity, DIRECTORY, save
from pilot_support import verify_inputs


def validate_abort():
    aborted = read('artifacts/phase8/abort.json')
    frozen = read('artifacts/phase8/freeze.json')
    manifest = read('artifacts/phase8/manifest.json')
    assert aborted['reason'] == 'approved_resource_abort'
    assert provenance() == frozen['provenance']
    assert evaluator_identity() == frozen['evaluator_sources']
    assert verify_inputs() == frozen['inputs']
    questions, excluded = candidate_inputs()
    validate_manifest(manifest, questions, excluded, frozen['provenance'], frozen['git_commit'])
    assert read('artifacts/phase8/evaluation_metadata.json') == questions
    historical = read('artifacts/phase8/historical_preservation.json')
    for path, expected in historical.items():
        assert sha(path) == expected, 'Historical file changed: ' + path
    by_id = {r['request_id']:r for r in manifest['requests']}
    records = []
    with sqlite3.connect(ROOT / read('configs/serving.json')['database']) as db:
        assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        assert db.execute('SELECT COUNT(*) FROM manifest').fetchone()[0] == 4000
        assert db.execute("SELECT value FROM metadata WHERE key='manifest'").fetchone()[0] == manifest['manifest_hash']
        assigned = db.execute('SELECT request_id,body,variant,response,checksum,identity,cache_key,assigned_at,completed_at FROM requests WHERE primary_unit=1 ORDER BY assigned_at').fetchall()
        for request_id, body, variant, raw, checksum, identity, key, assigned_at, completed_at in assigned:
            assert raw is not None, 'Lost in-flight exposure must remain explicitly unresolved'
            row = by_id[request_id]
            assert body == canonical({k:row[k] for k in Question.model_fields})
            assert identity == fingerprint(frozen['provenance'])
            assert variant == row['variant'] == assign(row['user_id'], frozen['provenance']['experiment_id'], frozen['provenance']['salt'])
            original = Store.checked(raw,checksum)
            record = read('artifacts/phase8/responses/' + request_id + '.json')
            assert original == record['original'] and original['question'] == row['question']
            assert original['status'] == record['status'] and record['primary'] and not record['cache_hit']
            assert all(record[k] == row[k] for k in ('request_id','user_id','question_id','variant'))
            assert assigned_at == record['assigned_at'] <= record['completed_at'] == completed_at
            cache = db.execute('SELECT owner,result,checksum FROM cache WHERE key=?',(key,)).fetchone()
            assert cache[0] == request_id and Store.checked(cache[1],cache[2]) == original
            records.append(record)
        deliveries = [json.loads(r[0]) for r in db.execute('SELECT response FROM deliveries')]
        originals = [r for r in deliveries if r['primary'] and not r['cache_hit']]
        assert len(originals) == len({r['request_id'] for r in originals}) == len(assigned)
        assert len(records) == aborted['completed'] < 4000
        with sqlite3.connect(DIRECTORY/'serving.sqlite3') as target:
            db.backup(target)
    rows, metrics = analyze(records,questions)
    for r in rows:
        if r['status'] != 'answered':
            assert not r['resolved'] and r['em'] == r['f1'] == 0
        if r.get('budget_violations'):
            assert r['status'] != 'answered' and not r['resolved']
        if r['variant'] == 'B':
            save(DIRECTORY/'trajectories'/(r['request_id']+'.json'), {k:r.get(k) for k in (
                'request_id','question_id','variant','status','termination_reason','trajectory',
                'agent_steps','retrieval_calls','llm_calls','total_tokens','token_source','budget_violations')})
    done = {r['request_id'] for r in records}
    pending = [r for r in manifest['requests'] if r['request_id'] not in done]
    assert len({r['user_id'] for r in records}) == len({r['question_id'] for r in records}) == len(records)
    assert len(pending)+len(records) == 4000
    elapsed = (datetime.fromisoformat(aborted['at'])-datetime.fromisoformat(records[0]['assigned_at'])).total_seconds()
    audit = dict(status='aborted',planned_sample_size=4000,completed=len(records),unexposed=len(pending),
        allocation_planned=dict(Counter(r['variant'] for r in manifest['requests'])),
        allocation_exposed=dict(Counter(r['variant'] for r in records)),
        complete=False,valid_for_final_confirmatory_inference=False,
        completed_checksums_verified=len(records),unique_primary_units=True,duplicate_primary_exposures=0,
        primary_cache_hits=0,missing_completed_results=0,lost_inflight_results=0,
        unchanged_pipeline_and_inputs=True,historical_files_preserved=len(historical),
        no_pilot_or_development_overlap=True,manifest_hash=manifest['manifest_hash'],
        stopping_rule=aborted,final_srm_performed=False,
        srm_reason='Final completed-experiment assignment audit was not reached',
        final_outcome_significance_tests_executed=False,
        primary_replay_performed=False,replay_reason='Primary experiment aborted before completion',
        elapsed_seconds_to_abort=elapsed)
    save(DIRECTORY/'results.json',rows)
    save(DIRECTORY/'integrity.json',audit)
    save(DIRECTORY/'pending_unexposed.json',pending)
    save(DIRECTORY/'checkpoint.json',dict(status='aborted_do_not_resume',completed_request_ids=sorted(done),
        pending_request_ids=[r['request_id'] for r in pending],completed=len(done),remaining=len(pending),
        manifest_hash=manifest['manifest_hash'],provenance=frozen['provenance'],abort=aborted))
    summary = dict(status='aborted',phase8_complete=False,freeze=frozen,integrity=audit,
        metrics_exposed_only=metrics,metric_denominator='Only the 70 actually exposed units; not a completed 4000-unit final experiment',
        final_inference_not_valid=True,simulated_satisfaction_only=True)
    save(DIRECTORY/'summary.json',summary)
    save(ROOT/'reports/phase8_summary.json',summary)
    save(ROOT/'reports/phase8_integrity.json',audit)
    save(ROOT/'reports/phase8_validation.json',dict(aborted_run_artifacts_verified=True,phase8_complete=False,**audit))
    save(DIRECTORY/'validation.json',dict(aborted_run_artifacts_verified=True,**audit))
    save(DIRECTORY/'failures.json',[{k:r.get(k) for k in ('request_id','question_id','variant','status','error','termination_reason','token_source','budget_violations')}
        for r in rows if r['status'] != 'answered' or r.get('token_source') == 'partial' or r.get('budget_violations')])
    print(json.dumps(audit,indent=2))
    print(json.dumps({v:metrics[v]['all'] for v in 'AB'},indent=2))


if __name__ == '__main__':
    validate_abort()
