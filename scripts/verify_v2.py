"""Independent final audit of the new experiment; never performs inference or outcome tests."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from rag_data.serving import Store,Question,canonical,fingerprint,assign
from rag_data.traffic import analyze,integrity
from final_v2 import D,C,load,durable
from final_experiment import save
from serve import read,sha
from pilot_support import verify_inputs


def main(snapshot_only=False):
    m,f,questions=load()
    assert (D/'complete.json').exists(),'Full v2 fixed horizon has not completed'
    assert verify_inputs()==f['inputs']
    for entry in read('reports/phase8_payload_review.json')['files']:
        assert sha(entry['path'])==entry['sha256'],'Original aborted-run evidence changed'
    for path,value in read('artifacts/phase8/historical_preservation.json').items():
        assert sha(path)==value,'Prior phase artifact changed'
    original=read('artifacts/phase8/manifest.json')
    pre_cap=read('artifacts/phase8_v2/amendments/pre_cache_cap/manifest.json')
    assert pre_cap['requests']==m['requests'],'Runtime amendment changed assignments'
    assert {r['question_id']for r in original['requests']}=={r['question_id']for r in m['requests']}
    assert not {r['request_id']for r in original['requests']}&{r['request_id']for r in m['requests']}
    rows=[]
    live_database=ROOT/C['database']
    database=live_database if live_database.exists()and not snapshot_only else D/'serving.sqlite3'
    with sqlite3.connect(database)as db:
        assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
        assert db.execute('SELECT COUNT(*),COUNT(response)FROM requests WHERE primary_unit=1').fetchone()==(4000,4000)
        assert db.execute('SELECT COUNT(*)FROM manifest').fetchone()[0]==4000
        assert db.execute("SELECT value FROM metadata WHERE key='manifest'").fetchone()[0]==m['manifest_hash']
        deliveries=[json.loads(r[0])for r in db.execute('SELECT response FROM deliveries')]
        primary_deliveries=[r for r in deliveries if r['primary']and not r['cache_hit']]
        assert len(primary_deliveries)==len({r['request_id']for r in primary_deliveries})==4000
        for q in m['requests']:
            record=json.loads((D/'responses'/(q['request_id']+'.json')).read_bytes())
            assert all(record[k]==q[k]for k in ('request_id','user_id','question_id','variant'))
            assert record['original']['question']==q['question']
            assert not {'gold_answer','type','supporting_facts'}&set(record['original'])
            assert record['serving_fingerprint']==fingerprint(f['provenance'])
            assert record['status']==record['original']['status']and record['primary']and not record['cache_hit']
            body,variant,key,identity,raw,checksum=db.execute(
                'SELECT body,variant,cache_key,identity,response,checksum FROM requests WHERE request_id=?',(q['request_id'],)).fetchone()
            assert body==canonical({k:q[k]for k in Question.model_fields})
            assert variant==q['variant']==assign(q['user_id'],f['provenance']['experiment_id'],f['provenance']['salt'])
            assert identity==fingerprint(f['provenance'])and Store.checked(raw,checksum)==record['original']
            owner,cache,checksum=db.execute('SELECT owner,result,checksum FROM cache WHERE key=?',(key,)).fetchone()
            assert owner==q['request_id']and Store.checked(cache,checksum)==record['original']
            r=record['original']
            if r.get('budget_violations'):
                assert r['status']!='answered'
            if variant=='A'and r['status']=='answered':
                assert r['llm_calls']==r['retrieval_calls']==1
            if variant=='B':
                assert r['llm_calls']is None or r['llm_calls']<=4
                assert r['retrieval_calls']is None or r['retrieval_calls']<=3
                if r.get('total_tokens')is not None and r['total_tokens']>20000:
                    assert r.get('budget_violations')and r['status']!='answered'
            rows.append(record)
        if database!=D/'serving.sqlite3':
            with sqlite3.connect(D/'serving.sqlite3')as target:
                db.backup(target)
    audit=integrity(m,rows)
    assert audit['all_completed']and not audit['srm_anomaly'],'Allocation anomaly requires investigation'
    evaluated,metrics=analyze(rows,questions)
    assert read('artifacts/phase8_v2/results.json')==evaluated
    summary=read('artifacts/phase8_v2/summary.json')
    assert summary['metrics']==metrics and summary['integrity']==audit
    assert len({r['user_id']for r in evaluated})==len({r['question_id']for r in evaluated})==4000
    for r in evaluated:
        if r['status']!='answered':
            assert not r['resolved']and r['em']==r['f1']==0
        if r['variant']=='B':
            save(D/'trajectories'/(r['request_id']+'.json'),{k:r.get(k)for k in (
                'request_id','question_id','variant','status','termination_reason','trajectory','agent_steps',
                'retrieval_calls','llm_calls','input_tokens','output_tokens','total_tokens','charged_tokens','budget_violations','token_source')})
    replay=read('artifacts/phase8_v2/replay.json')
    assert replay['n']==len(replay['records'])==100 and replay['excluded_from_primary']
    for r in replay['records']:
        original=next(x for x in rows if x['request_id']==r['request_id'].removesuffix('-replay'))
        assert r['original']==original['original']and r['variant']==original['variant']and r['user_id']==original['user_id']
        assert r['cache_hit']and not r['primary']
        assert r['llm_calls']==r['retrieval_calls']==r['input_tokens']==r['output_tokens']==r['total_tokens']==0
    assert f['provenance']['ram_prompt_cache_max_MiB']==512
    attestation=read('artifacts/phase8_v2/backend_cap_attestation.json')
    assert attestation['verified_cache_max_MiB']==512 and attestation['model_workers']
    assert all(worker['cache_environment_verified']for worker in attestation['model_workers'])
    validation=dict(all_checks_passed=True,n=4000,allocation=audit['allocation'],unique_users=4000,unique_questions=4000,
        primary_cache_hits=0,completed_checksums_verified=4000,duplicate_primary_exposures=0,
        original_v1_artifacts_preserved=True,original_scientific_configuration_unchanged=True,
        pre_amendment_assignments_unchanged=True,prior_v1_results_excluded=True,prior_exposure_disclosed=70,
        untouched_holdout=False,backend_cache_cap_MiB=512,backend_worker_cap_attested=True,
        full_manifest_hash=m['manifest_hash'],failures_unresolved_verified=True,replay_n=100,replay_zero_compute=True,
        trajectories=sum(r['variant']=='B'for r in evaluated),srm=audit,final_outcome_significance_tests_executed=False)
    save(D/'validation.json',validation)
    save(ROOT/'reports/phase8_v2_validation.json',validation)
    print(json.dumps(validation,indent=2))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--snapshot',action='store_true',help='Verify the portable DVC SQLite snapshot without a live serving database')
    main(snapshot_only=parser.parse_args().snapshot)
