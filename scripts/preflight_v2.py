"""Development-only loaded memory soak. No final manifest question is sent to inference."""
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from rag_data.serving import assign
from rag_data.resource_control import ResourceMonitor
from final_v2 import D,C,BASE,post,provenance,save
from serve import dependencies,json_get,read
from final_experiment import resource


def main():
    dependencies()
    assert json_get(BASE+'/ready')['status']=='ready'
    p=provenance()
    session=str(time.time_ns())
    directory=D/'preflight_sessions'/session
    monitor=ResourceMonitor(C,directory/'memory.jsonl').start()
    records=[]
    started=time.monotonic()
    questions=['Who directed the film Jaws?']*6+[q['question']for q in read('data/processed/development.json')]
    try:
        for i,question in enumerate(questions):
            variant='A'if i%2==0 else'B'
            user=next(f'v2-soak-user-{n}'for n in range(100)if assign(f'v2-soak-user-{n}',p['experiment_id'],p['salt'])==variant)
            body=dict(request_id=f'v2-preflight-{session}-{i:03d}',user_id=user,question_id=f'v2-preflight-question-{session}-{i:03d}',question=question)
            response=post(body)
            assert response['variant']==variant and not response['primary']and not response['cache_hit']
            assert response['status']in ('answered','refused','invalid_output'),response['status']
            if i<6:
                assert response['status']=='answered'
            records.append(response)
            save(directory/'responses'/(body['request_id']+'.json'),response)
            if monitor.snapshot().get('must_pause'):
                raise RuntimeError('Loaded soak crossed resource-admission floor; restore resources before primary launch')
        snapshot=monitor.snapshot()
        assert snapshot['ram_available_bytes']>=C['resume_ram_bytes'],'Insufficient loaded RAM headroom'
        deadline=time.monotonic()+C['resume_stable_seconds']+5
        while snapshot.get('safe_seconds',0)<C['resume_stable_seconds']:
            assert time.monotonic()<deadline and not snapshot.get('must_pause'),'Loaded recovery gate is not stable'
            time.sleep(1)
            snapshot=monitor.snapshot()
        save(D/'api_smoke.json',dict(records=records,development_or_handwritten_only=True,
            candidate_inference_calls=0,elapsed_seconds=time.monotonic()-started,resources=resource(),
            monitor=snapshot,both_variants_ready=True,session=session,uncached_soak_verified=True))
        print(json.dumps(dict(soak_requests=len(records),elapsed_seconds=time.monotonic()-started,resources=resource())),flush=True)
    finally:
        monitor.close()


if __name__=='__main__':
    main()
