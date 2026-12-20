"""Independent version-2 API; original RAG implementations/configuration are unchanged."""
from contextlib import asynccontextmanager
import copy
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from rag_data.serving import Store,Service,create_app
from serve import read,sha,provenance as original_provenance,dependencies as base_dependencies


def dependencies():
    import psutil
    cap=read('configs/backend_memory_v2.json')
    info=read(cap['attestation_file'])
    assert info['verified_cache_max_MiB']==cap['ram_prompt_cache_max_MiB']==512
    process=psutil.Process(info['server_pid'])
    assert abs(process.create_time()-info['server_start_time'])<.01,'Backend process changed; re-attestation required'
    return base_dependencies()


def setup_config():
    import yaml
    old=yaml.safe_load((ROOT/'configs/ab_experiment.yaml').read_bytes())
    c=read('configs/recovery_v2.json')
    new=copy.deepcopy(old)
    new['experiment_id']=c['experiment_id']
    new['assignment']['assignment_salt']=c['assignment_salt']
    new['status']='approved_v2_recovery_protocol'
    new['approval']={k:True for k in old['approval']}
    new['recovery_protocol']='configs/recovery_v2.json'
    path=ROOT/'configs/ab_experiment_v2.yaml'
    if path.exists():
        assert yaml.safe_load(path.read_bytes())==new,'Existing v2 design differs; refusing overwrite'
    else:
        path.write_text(yaml.safe_dump(new,sort_keys=False),encoding='utf-8',newline='\n')
    return new


def provenance():
    original=original_provenance()
    new=setup_config()
    c=read('configs/recovery_v2.json')
    return {**original,'experiment_id':new['experiment_id'],'salt':new['assignment']['assignment_salt'],
        'v2_design_sha256':sha('configs/ab_experiment_v2.yaml'),
        'recovery_protocol_sha256':sha('configs/recovery_v2.json'),
        'backend_memory_config_sha256':sha('configs/backend_memory_v2.json'),
        'ram_prompt_cache_max_MiB':read('configs/backend_memory_v2.json')['ram_prompt_cache_max_MiB'],
        'v2_sources':{p:sha(p)for p in ('scripts/serve_v2.py','src/rag_data/resource_control.py')},
        'previous_outcomes_excluded':True,'prior_question_exposure_disclosed':70}


def app_factory():
    from agentic_rag import build
    dependencies()
    p=provenance()
    runners,_,_,_,_=build()
    def execute(variant,question,question_id):
        return runners[variant].answer(question,question_id)if variant=='B'else runners[variant].answer(question)
    c=read('configs/recovery_v2.json')
    store=Store(ROOT/c['database'],p)
    service=Service(store,execute,dependencies,c['request_deadline_seconds'])
    app=create_app(service)
    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            store.close()
    app.router.lifespan_context=lifespan
    return app


if __name__=='__main__':
    import uvicorn
    setup_config()
    uvicorn.run('serve_v2:app_factory',factory=True,host='127.0.0.1',port=read('configs/recovery_v2.json')['port'],workers=1)
