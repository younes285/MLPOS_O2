"""New fixed-cohort randomized replication with outcome-blind resource pause/resume."""
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from filelock import FileLock
from rag_data.serving import Store,Question,assign,fingerprint,canonical,utc
from rag_data.resource_control import ResourceMonitor
from rag_data.traffic import manifest as old_manifest,analyze,integrity,operational_abort
from serve import read,sha,json_get,dependencies
from serve_v2 import provenance,setup_config
from final_experiment import candidate_inputs,save,resource
from pilot_support import verify_inputs

D=ROOT/'artifacts/phase8_v2'
C=read('configs/recovery_v2.json')
BASE='http://127.0.0.1:'+str(C['port'])


def sources():
    return {p:sha(p)for p in ('scripts/final_v2.py','scripts/serve_v2.py','src/rag_data/resource_control.py',
        'src/rag_data/traffic.py','src/rag_data/serving.py','src/rag_data/answer_eval.py',
        'configs/recovery_v2.json','configs/ab_experiment_v2.yaml','configs/backend_memory_v2.json')}


def make_manifest(questions,excluded,p,commit):
    value=old_manifest(questions,excluded,p,commit)
    for i,row in enumerate(value['requests']):
        row['request_id']=f"{C['namespace']}-primary-{i:04d}"
        row['user_id']=f"{C['namespace']}-user-{i:04d}"
        row['variant']=assign(row['user_id'],p['experiment_id'],p['salt'])
    value['primary_namespace']=C['namespace']
    value.pop('manifest_hash')
    return {**value,'manifest_hash':fingerprint(value)}


def freeze():
    setup_config()
    if (D/'manifest.json').exists():
        raise ValueError('v2 manifest already exists; never refreeze')
    p=provenance()
    inputs=verify_inputs()
    questions,excluded=candidate_inputs()
    commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD']).decode().strip()
    value=make_manifest(questions,excluded,p,commit)
    save(D/'manifest.json',value)
    save(D/'evaluation_metadata.json',questions)
    save(D/'freeze.json',dict(created_at=utc(),git_commit=commit,provenance=p,inputs=inputs,
        manifest_hash=value['manifest_hash'],execution_sources=sources(),prior_exposure=70,
        prior_results_excluded=True,approved_rerun_all_4000=True,untouched_holdout=False,
        scientific_design_source='configs/ab_experiment.yaml',recovery_protocol=C))
    s=Store(ROOT/C['database'],p)
    try:
        s.register_manifest(value)
        with s.db()as db:
            assert db.execute('SELECT COUNT(*)FROM requests').fetchone()[0]==0
    finally:
        s.close()
    for path in sources():
        target=D/'execution_source_snapshot'/path
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes((ROOT/path).read_bytes())
    print(json.dumps(dict(frozen=True,n=4000,allocation=dict(Counter(r['variant']for r in value['requests'])),manifest_hash=value['manifest_hash'])))


def load():
    f=json.loads((D/'freeze.json').read_bytes())
    m=json.loads((D/'manifest.json').read_bytes())
    assert provenance()==f['provenance']and sources()==f['execution_sources'],'Incompatible v2 source/config resume'
    questions,excluded=candidate_inputs()
    assert m==make_manifest(questions,excluded,provenance(),f['git_commit']),'Manifest mismatch'
    assert json.loads((D/'evaluation_metadata.json').read_bytes())==questions
    return m,f,questions


def post(body):
    req=urllib.request.Request(BASE+'/questions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=C['request_timeout_seconds'])as response:
        return json.load(response)


def durable(row):
    with sqlite3.connect(ROOT/C['database'])as db:
        value=db.execute('SELECT body,variant,response,checksum,identity,assigned_at,completed_at FROM requests WHERE request_id=?',(row['request_id'],)).fetchone()
        if not value:
            return None
        assert value[0]==canonical({k:row[k]for k in Question.model_fields})and value[1]==row['variant']
        assert value[4]==fingerprint(provenance())
        if value[2]is None:
            raise RuntimeError('Assigned operation unfinished; reconcile owner recovery without inference retry')
        original=Store.checked(value[2],value[3])
        delivery=db.execute('SELECT response FROM deliveries WHERE request_id=? ORDER BY sequence LIMIT 1',(row['request_id'],)).fetchone()
        if delivery:
            result=json.loads(delivery[0])
            assert result['original']==original
            return result
        return dict(**row,original=original,status=original['status'],cache_hit=False,primary=True,
            duplicate_delivery=False,serving_fingerprint=value[4],assigned_at=value[5],completed_at=value[6],
            pipeline_fingerprint=provenance()['pipeline_fingerprint'],delivery_recovered=True)


def checkpoint(done,state,extra=None):
    m=json.loads((D/'manifest.json').read_bytes())
    ids={r['request_id']for r in done}
    value=dict(state=state,at=utc(),completed=len(done),remaining=4000-len(done),total=4000,
        completed_request_ids=sorted(ids),pending_request_ids=[r['request_id']for r in m['requests']if r['request_id']not in ids],
        manifest_hash=m['manifest_hash'],provenance=m['provenance'],**(extra or {}))
    save(D/'checkpoint.json',value)


def wait_resources(monitor,done,initial=False):
    s=monitor.snapshot()
    if not initial and not s.get('must_pause',True):
        return 0
    start=time.monotonic()
    prior=json.loads((D/'pause_totals.json').read_bytes())if (D/'pause_totals.json').exists()else {'seconds':0}
    event=str(time.time_ns())
    checkpoint(done,'WAITING_RESOURCE',dict(resources=s))
    save(D/'pauses'/(event+'-start.json'),dict(at=utc(),completed=len(done),resources=s,initial=initial))
    last_log=0
    while True:
        s=monitor.snapshot()
        elapsed=time.monotonic()-start
        if elapsed>C['max_incident_pause_seconds']or prior['seconds']+elapsed>C['max_cumulative_pause_seconds']:
            checkpoint(done,'TERMINATED_ADMINISTRATIVE',dict(resources=s))
            raise RuntimeError('Prospective resource pause time limit exceeded')
        if s.get('monitor_error'):
            raise RuntimeError('Telemetry persistence failed; no further dispatch allowed')
        if s.get('safe_seconds',0)>=C['resume_stable_seconds']:
            dependencies()
            assert json_get(BASE+'/ready')['status']=='ready'
            monitor.acknowledge_resume()
            save(D/'pauses'/(event+'-finish.json'),dict(at=utc(),seconds=elapsed,completed=len(done),resources=s))
            save(D/'pause_totals.json',dict(seconds=prior['seconds']+elapsed))
            checkpoint(done,'RUNNING',dict(resources=s))
            return elapsed
        if elapsed-last_log>=30:
            print(json.dumps(dict(state='WAITING_RESOURCE',completed=len(done),remaining=4000-len(done),resources=s)),flush=True)
            last_log=elapsed
        time.sleep(1)


def wait_service(done):
    started=None
    prior=json.loads((D/'pause_totals.json').read_bytes())if (D/'pause_totals.json').exists()else {'seconds':0}
    while True:
        try:
            assert json_get(BASE+'/ready')['status']=='ready'
        except Exception:
            if started is None:
                started=time.monotonic()
                checkpoint(done,'PAUSED_SERVICE')
                save(D/'service_pauses'/(str(time.time_ns())+'.json'),dict(at=utc(),completed=len(done)))
            elapsed=time.monotonic()-started
            if elapsed>C['max_incident_pause_seconds']or prior['seconds']+elapsed>C['max_cumulative_pause_seconds']:
                checkpoint(done,'TERMINATED_SERVICE_OUTAGE')
                raise RuntimeError('Predeclared service recovery limit exceeded')
            time.sleep(5)
            continue
        elapsed=time.monotonic()-started if started is not None else 0
        if started is not None:
            save(D/'pause_totals.json',dict(seconds=prior['seconds']+elapsed))
        return elapsed


def resume_records(m):
    done=[]
    for row in m['requests']:
        path=D/'responses'/(row['request_id']+'.json')
        if path.exists():
            result=json.loads(path.read_bytes())
            assert durable(row)['original']==result['original']
            assert all(result[k]==row[k]for k in ('request_id','user_id','question_id','variant'))
            done.append(result)
    assert len({r['request_id']for r in done})==len(done)
    return done


def run():
    m,f,_=load()
    assert not (D/'complete.json').exists(),'v2 already complete; refusing inference'
    assert json_get(BASE+'/experiment')['serving_fingerprint']==fingerprint(f['provenance'])
    done=resume_records(m)
    existing={r['request_id']for r in done}
    monitor=ResourceMonitor(C,D/'memory_telemetry.jsonl').start()
    started=time.monotonic()
    session=str(time.time_ns())
    save(D/'sessions'/(session+'-start.json'),dict(at=utc(),completed_before=len(done),resources=resource()))
    paused=0
    newly_completed=0
    try:
        paused+=wait_resources(monitor,done,initial=True)
        for row in m['requests']:
            if row['request_id']in existing:
                continue
            paused+=wait_resources(monitor,done)
            # Keep the original error-rate termination rule. Resource classification alone changes.
            reason=operational_abort(done,2**40,2**40)
            if reason:
                checkpoint(done,'TERMINATED_ERROR_RATE')
                raise RuntimeError(reason)
            result=durable(row)
            if result is None:
                paused+=wait_service(done)  # Outage before exposure pauses instead of manufacturing failed requests.
                paused+=wait_resources(monitor,done)
                try:
                    result=post({k:row[k]for k in Question.model_fields})
                except OSError as error:
                    save(D/'transport_events'/(str(time.time_ns())+'.json'),dict(at=utc(),request_id=row['request_id'],error=str(error)))
                    # Wait for the original request's durable completion; never resend its inference.
                    deadline=time.monotonic()+C['request_deadline_seconds']+10
                    while True:
                        try:
                            result=durable(row)
                            if result is not None:
                                break
                        except RuntimeError:
                            pass
                        if time.monotonic()>deadline:
                            checkpoint(done,'PAUSED_RECONCILIATION_REQUIRED')
                            raise RuntimeError('Exposure requires explicit service restart/reconciliation, not a retry')from error
                        time.sleep(1)
            assert all(result[k]==row[k]for k in ('request_id','user_id','question_id','variant'))
            assert result['serving_fingerprint']==fingerprint(f['provenance'])
            assert result['primary']and not result['cache_hit']
            save(D/'responses'/(row['request_id']+'.json'),result)
            done.append(result)
            newly_completed+=1
            elapsed=time.monotonic()-started
            eta=(4000-len(done))*(elapsed-paused)/newly_completed
            metrics=dict(session_elapsed_seconds=elapsed,session_active_seconds=elapsed-paused,session_pause_seconds=paused,
                estimated_remaining_seconds=eta,session_throughput=newly_completed/max(elapsed-paused,.001),
                operational_failures=sum(r['status']not in ('answered','refused','invalid_output')for r in done),
                primary_cache_hits=0,resources=monitor.snapshot())
            checkpoint(done,'RUNNING',metrics)
            if len(done)%C['progress_every']==0:
                progress=dict(at=utc(),completed=len(done),remaining=4000-len(done),total=4000,**metrics)
                with (D/'progress.jsonl').open('a',encoding='utf-8')as log:
                    log.write(json.dumps(progress)+'\n');log.flush()
                print(json.dumps(progress),flush=True)
        with sqlite3.connect(ROOT/C['database'])as db:
            assert db.execute('SELECT COUNT(*),COUNT(response)FROM requests WHERE primary_unit=1').fetchone()==(4000,4000)
            first,last=db.execute('SELECT MIN(assigned_at),MAX(completed_at)FROM requests WHERE primary_unit=1').fetchone()
        save(D/'complete.json',dict(at=utc(),n=4000,manifest_hash=m['manifest_hash'],first_assignment=first,last_completion=last))
        checkpoint(done,'COMPLETED')
        save(D/'sessions'/(session+'-finish.json'),dict(at=utc(),completed_now=newly_completed,elapsed_seconds=time.monotonic()-started,pause_seconds=paused))
    finally:
        monitor.close()


def evaluate():
    m,f,questions=load()
    assert (D/'complete.json').exists(),'Do not evaluate an incomplete live experiment'
    records=[json.loads((D/'responses'/(r['request_id']+'.json')).read_bytes())for r in m['requests']]
    audit=integrity(m,records)
    rows,metrics=analyze(records,questions)
    save(D/'results.json',rows)
    save(D/'integrity.json',audit)
    summary=dict(status='complete',phase8_complete=True,experiment_id=C['experiment_id'],freeze=f,integrity=audit,
        metrics=metrics,prior_results_excluded=True,prior_exposure_disclosed=70,untouched_holdout=False,
        final_outcome_significance_tests_executed=False)
    save(D/'summary.json',summary)
    save(ROOT/'reports/phase8_v2_summary.json',summary)
    save(ROOT/'reports/phase8_v2_integrity.json',audit)
    print(json.dumps({v:metrics[v]['all']for v in ('all','A','B')},indent=2))


def replay():
    m,_,_=load()
    assert (D/'complete.json').exists()
    assert not (D/'replay.json').exists(),'Replay already recorded'
    records=[]
    started=time.monotonic()
    for row in m['requests'][:100]:
        body={k:row[k]for k in Question.model_fields}
        body['request_id']+='-replay'
        answer=post(body)
        assert answer['variant']==row['variant']and answer['cache_hit']and not answer['primary']
        assert answer['total_tokens']==answer['llm_calls']==answer['retrieval_calls']==0
        assert answer['original']==durable(row)['original']
        save(D/'replay_responses'/(body['request_id']+'.json'),answer)
        records.append(answer)
    elapsed=time.monotonic()-started
    save(D/'replay.json',dict(n=100,records=records,elapsed_seconds=elapsed,requests_per_second=100/elapsed,
        new_tokens=0,new_llm_calls=0,new_retrieval_calls=0,excluded_from_primary=True))
    print(json.dumps(dict(replay_n=100,seconds=elapsed,new_tokens=0,new_llm_calls=0)))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['freeze','run','evaluate','replay'])
    command=parser.parse_args().command
    if command=='run':
        with FileLock(str(ROOT/'.serving/v2/runner.lock'),timeout=0):
            run()
    else:
        globals()[command]()
