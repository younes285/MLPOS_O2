"""Phase 8 fixed-horizon traffic runner. No outcome testing, tuning, or inference retries."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
import psutil
from rag_data.serving import Question, Store, canonical, fingerprint, failure, utc
from rag_data.traffic import manifest, validate_manifest, analyze, integrity, operational_abort
from filelock import FileLock
from serve import provenance, dependencies, read, sha, json_get
from pilot_support import verify_inputs

DIRECTORY = ROOT / 'artifacts/phase8'
BASE = 'http://127.0.0.1:8000'


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='\n') as output:
        output.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def git_head():
    return subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD']).decode().strip()


def candidate_inputs():
    summary = read('reports/dataset_summary.json')['fingerprints']
    for name in ('candidate_pool', 'development', 'pilot'):
        if sha('data/processed/' + name + '.json') != summary[name + '.json']:
            raise ValueError('Frozen split fingerprint mismatch: ' + name)
    candidates = read('data/processed/candidate_pool.json')
    excluded = {q['question_id'] for name in ('development', 'pilot') for q in read('data/processed/' + name + '.json')}
    return candidates, excluded


def evaluator_identity():
    return {p: sha(p) for p in ('scripts/final_experiment.py', 'src/rag_data/traffic.py', 'src/rag_data/answer_eval.py')}


def freeze():
    if (DIRECTORY / 'manifest.json').exists():
        raise ValueError('Manifest already frozen; use run/resume, never regenerate')
    status = subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain', '--untracked-files=no']).decode()
    if status.strip():
        raise ValueError('Tracked tree must be clean before freeze')
    validation = read('reports/phase7_validation.json')
    if not validation['all_tests_passed'] or not validation['real_serving_verified']:
        raise ValueError('Phase 7 acceptance gate has not passed')
    published = read('reports/phase7_publication.json')
    if not published['implementation_remote_matches_local_verified']:
        raise ValueError('Phase7 must be published before final candidate access')
    subprocess.run(['git', '-C', str(ROOT), 'merge-base', '--is-ancestor', published['implementation_commit'], git_head()], check=True)
    approval = read('reports/phase8_authorization.json')
    if approval['approved_phase7_commit'] != git_head() or not approval['final_inference_authorized']:
        raise ValueError('Current Phase8 approval does not bind this published Phase7 commit')
    p = provenance()
    inputs = verify_inputs()
    candidates, excluded = candidate_inputs()
    value = manifest(candidates, excluded, p, git_head())
    save(DIRECTORY / 'manifest.json', value)
    # Ground truth remains a separate artifact; serving receives only the inference manifest.
    save(DIRECTORY / 'evaluation_metadata.json', candidates)
    freeze_record = dict(provenance=p, manifest_hash=value['manifest_hash'], git_commit=git_head(),
                         evaluator_sources=evaluator_identity(), inputs=inputs, created_at=utc(),
                         experiment='O2_RAG_Final_AB', sample_size=4000, inference_retries=0,
                         authorization=approval, question_type_counts=dict(Counter(q['type'] for q in candidates)))
    save(DIRECTORY / 'freeze.json', freeze_record)
    store = Store(ROOT / read('configs/serving.json')['database'], p)
    try:
        store.register_manifest(value)
    finally:
        store.close()
    print(json.dumps({'frozen': True, 'n': len(value['requests']), 'allocation': dict(Counter(r['variant'] for r in value['requests'])),
                      'manifest_hash': value['manifest_hash']}))


def load_frozen():
    value = json.loads((DIRECTORY / 'manifest.json').read_bytes())
    frozen = json.loads((DIRECTORY / 'freeze.json').read_bytes())
    if provenance() != frozen['provenance'] or evaluator_identity() != frozen['evaluator_sources']:
        raise ValueError('Incompatible execution or evaluator resume')
    if value['manifest_hash'] != frozen['manifest_hash'] or git_head() != frozen['git_commit']:
        raise ValueError('Manifest or pre-exposure Git commit changed')
    if read('reports/phase8_authorization.json') != frozen['authorization']:
        raise ValueError('Execution authorization changed')
    candidates, excluded = candidate_inputs()
    validate_manifest(value, candidates, excluded, provenance(), frozen['git_commit'])
    if json.loads((DIRECTORY / 'evaluation_metadata.json').read_bytes()) != candidates:
        raise ValueError('Ground truth sidecar changed')
    return value, frozen, candidates


def post(body):
    request = urllib.request.Request(BASE + '/questions', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=315) as response:
        return json.load(response)


def resource(gpu=True):
    result = dict(at=utc(), ram_available_bytes=psutil.virtual_memory().available,
                  disk_free_bytes=shutil.disk_usage(ROOT).free, cpu_percent=psutil.cpu_percent())
    if not gpu:
        return result
    try:
        result['gpu'] = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu',
                  '--format=csv,noheader,nounits'], timeout=5).decode().strip()
    except (OSError, subprocess.SubprocessError):
        result['gpu'] = 'unavailable'
    return result


def durable_result(row):
    """Read completion without resending a request after unknown HTTP delivery."""
    path = ROOT / read('configs/serving.json')['database']
    with sqlite3.connect(path) as db:
        value = db.execute('SELECT body,variant,response,checksum,assigned_at,completed_at,identity FROM requests WHERE request_id=?', (row['request_id'],)).fetchone()
    if not value:
        return None
    if value[0] != canonical({k: row[k] for k in Question.model_fields}) or value[1] != row['variant'] or value[6] != fingerprint(provenance()):
        raise ValueError('Durable identity mismatch')
    if value[2] is None:
        raise RuntimeError('Unfinished exposure: wait for completion or restart service recovery; do not resend')
    original = Store.checked(value[2], value[3])
    return {**row, 'original': original, 'status': original['status'], 'experiment_id': provenance()['experiment_id'],
            'pipeline_fingerprint': provenance()['pipeline_fingerprint'], 'serving_fingerprint': fingerprint(provenance()),
            'cache_hit': False, 'duplicate_delivery': False, 'primary': True,
            'assigned_at': value[4], 'completed_at': value[5], 'delivery_recovered_from_durable_store': True,
            'actual_serving_latency_ms': None}


def run():
    value, frozen, _ = load_frozen()
    dependencies()
    if json_get(BASE + '/experiment')['serving_fingerprint'] != fingerprint(frozen['provenance']):
        raise ValueError('API provenance mismatch')
    if json_get(BASE + '/ready')['status'] != 'ready':
        raise ValueError('API is not ready')
    if (DIRECTORY / 'complete.json').exists():
        raise ValueError('Primary experiment already complete; refusing new inference')
    preflight = resource()
    if preflight['ram_available_bytes'] < 512 * 2**20 or preflight['disk_free_bytes'] < 2 * 2**30:
        raise RuntimeError('Insufficient resources')
    save(DIRECTORY / f'preflight-{time.time_ns()}.json', preflight)
    results = []
    for row in value['requests']:
        path = DIRECTORY / 'responses' / (row['request_id'] + '.json')
        if path.exists():
            saved = json.loads(path.read_bytes())
            original = durable_result(row)
            if original is None or saved['original'] != original['original']:
                raise ValueError('Saved response differs from durable service completion')
            if any(saved[k] != row[k] for k in ('request_id','user_id','question_id','variant')):
                raise ValueError('Saved response identity differs from manifest')
            results.append(saved)
    if len(results) == 4000:
        save(DIRECTORY / 'complete.json', dict(at=utc(), n=4000, manifest_hash=value['manifest_hash']))
        return
    previous = {r['request_id'] for r in results}
    start, low_since, last_report = time.perf_counter(), None, 0
    executed_now = 0
    # Each session is immutable evidence; the checkpoint is the resumable current view.
    session_id = str(time.time_ns())
    save(DIRECTORY / 'sessions' / (session_id + '-start.json'), dict(at=utc(), completed_before=len(results), preflight=preflight))
    for row in value['requests']:
        if row['request_id'] in previous:
            continue
        snapshot = resource(gpu=False)
        low_since = (low_since or time.perf_counter()) if snapshot['ram_available_bytes'] < 512 * 2**20 else None
        reason = operational_abort(results, snapshot['ram_available_bytes'], snapshot['disk_free_bytes'],
                                   time.perf_counter() - low_since if low_since else 0)
        if reason:
            save(DIRECTORY / 'abort.json', dict(reason=reason, at=utc(), completed=len(results), resources=snapshot))
            raise RuntimeError(reason)
        # Recover durable completions first. Never automatically retry an exposed model call.
        response = durable_result(row)
        if response is None:
            try:
                response = post({k: row[k] for k in Question.model_fields})
            except (OSError, urllib.error.URLError) as error:
                save(DIRECTORY / 'transport_error.json', dict(request_id=row['request_id'], error=str(error), at=utc()))
                response = durable_result(row)
                if response is None:
                    raise RuntimeError('API delivery failed before a durable exposure; pause without automatic retry') from error
        if any(response[k] != row[k] for k in ('request_id', 'user_id', 'question_id', 'variant')) or response['serving_fingerprint'] != fingerprint(frozen['provenance']):
            raise ValueError('Assignment or runtime provenance mismatch; abort')
        if not response['primary'] or response['cache_hit'] and not response['duplicate_delivery']:
            raise ValueError('Ineligible primary cache exposure')
        save(DIRECTORY / 'responses' / (row['request_id'] + '.json'), response)
        results.append(response)
        executed_now += 1
        elapsed = time.perf_counter() - start
        if len(results) % 100 == 0 or len(results) == 4000:
            snapshot = resource()
            failures = sum(r['status'] not in ('answered', 'refused', 'invalid_output') for r in results)
            done_ids = {x['request_id'] for x in results}
            progress = dict(at=utc(), completed=len(results), total=4000, remaining=4000-len(results),
                session_elapsed_seconds=elapsed, session_throughput=executed_now/elapsed,
                estimated_remaining_seconds=(4000-len(results))*elapsed/executed_now,
                operational_failures=failures, primary_cache_hits=sum(r['cache_hit'] for r in results), resources=snapshot,
                completed_request_ids=[r['request_id'] for r in results],
                pending_request_ids=[r['request_id'] for r in value['requests'] if r['request_id'] not in done_ids],
                manifest_hash=value['manifest_hash'], provenance=frozen['provenance'])
            save(DIRECTORY / 'checkpoint.json', progress)
            with (DIRECTORY / 'resources.jsonl').open('a', encoding='utf-8') as output:
                output.write(json.dumps({k:v for k,v in progress.items() if k not in ('completed_request_ids','pending_request_ids','provenance')}) + '\n')
                output.flush()
                os.fsync(output.fileno())
            print(json.dumps({k:v for k,v in progress.items() if k not in ('completed_request_ids','pending_request_ids','provenance')}), flush=True)
            last_report = elapsed
    with sqlite3.connect(ROOT / read('configs/serving.json')['database']) as db:
        first, last = db.execute('SELECT MIN(assigned_at),MAX(completed_at) FROM requests WHERE primary_unit=1').fetchone()
    save(DIRECTORY / 'complete.json', dict(at=utc(), n=len(results), manifest_hash=value['manifest_hash'],
                                          session_elapsed_seconds=time.perf_counter()-start,
                                          primary_first_assignment=first, primary_last_completion=last))
    save(DIRECTORY / 'sessions' / (session_id + '-finish.json'), dict(at=utc(), completed_now=executed_now,
                                                                  elapsed_seconds=time.perf_counter()-start))


def evaluate():
    value, frozen, questions = load_frozen()
    records = []
    for row in value['requests']:
        path = DIRECTORY / 'responses' / (row['request_id'] + '.json')
        if path.exists():
            records.append(json.loads(path.read_bytes()))
        else:
            saved = durable_result(row)
            records.append(saved if saved else {**row, 'original': failure(row['question'], 'not_exposed', 'experiment not complete'),
                          'status': 'not_exposed', 'pipeline_fingerprint': provenance()['pipeline_fingerprint'], 'cache_hit': False})
    audit = integrity(value, records)
    rows, metrics = analyze(records, questions)
    save(DIRECTORY / 'results.json', rows)
    save(DIRECTORY / 'integrity.json', audit)
    save(ROOT / 'reports/phase8_integrity.json', audit)
    summary = dict(experiment_id=frozen['provenance']['experiment_id'], freeze=frozen, integrity=audit,
                   metrics=metrics, final_outcome_tests_executed=False, simulated_satisfaction_only=True)
    save(DIRECTORY / 'summary.json', summary)
    save(ROOT / 'reports/phase8_summary.json', summary)
    print(json.dumps({'allocation':audit['allocation'], 'complete':audit['all_completed'], 'metrics':{v:metrics[v]['all'] for v in 'AB'}}))


def replay():
    value, _, _ = load_frozen()
    if not (DIRECTORY / 'complete.json').exists():
        raise ValueError('Replay follows completed primary experiment only')
    if (DIRECTORY / 'replay.json').exists():
        raise ValueError('Replay already recorded; preserve it')
    records = []
    started = time.perf_counter()
    for row in value['requests'][:100]:
        body = {k: row[k] for k in Question.model_fields}
        body['request_id'] = row['request_id'] + '-cache-replay'
        response = post(body)
        original = durable_result(row)['original']
        assert response['variant'] == row['variant'] and response['cache_hit'] and not response['primary']
        assert response['total_tokens'] == response['retrieval_calls'] == response['llm_calls'] == 0
        assert response['original'] == original
        records.append(response)
    elapsed = time.perf_counter() - started
    save(DIRECTORY / 'replay.json', dict(records=records, n=len(records), elapsed_seconds=elapsed,
         requests_per_second=len(records)/elapsed, new_tokens=0, new_llm_calls=0, new_retrieval_calls=0,
         sticky_assignments_verified=True, excluded_from_primary_sample=True))
    print(json.dumps(dict(n=len(records), seconds=elapsed, throughput=len(records)/elapsed, new_tokens=0, new_llm_calls=0)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['freeze', 'run', 'evaluate', 'replay'])
    args = parser.parse_args()
    if args.command == 'run':
        with FileLock(str(ROOT / '.serving/phase8-runner.lock'), timeout=0):
            run()
    else:
        globals()[args.command]()
