"""Preserve and apply an explicitly approved runtime-only amendment before any primary exposure."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import sqlite3
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from serve import read,sha
from rag_data.serving import Store,fingerprint
from final_experiment import save,candidate_inputs

D=ROOT/'artifacts/phase8_v2'
B=D/'amendments/pre_cache_cap'


def preserve():
    from final_v2 import load,C
    m,f,_=load()
    B.mkdir(parents=True,exist_ok=True)
    for name in ('manifest.json','freeze.json','preflight_resource_failure.json'):
        target=B/name
        if target.exists():
            assert target.read_bytes()==(D/name).read_bytes()
        else:
            shutil.copyfile(D/name,target)
    for name,expected in f['execution_sources'].items():
        assert sha(name)==expected
        target=B/'execution_source_snapshot'/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,target)
    with sqlite3.connect(ROOT/C['database'])as source:
        assert source.execute('SELECT COUNT(*)FROM requests WHERE primary_unit=1').fetchone()[0]==0
        with sqlite3.connect(B/'serving.sqlite3')as target:
            source.backup(target)
    save(B/'authorization.json',dict(user_approval='Approve the 512 MiB backend RAM-cache cap and revalidate before execution',
        primary_exposures_before_amendment=0,prior_assignment_manifest_hash=m['manifest_hash'],assignments_will_not_change=True))
    print('Pre-amendment sources, manifest, freeze and SQLite evidence preserved')


def apply(register=True):
    from final_v2 import C,sources,make_manifest
    from serve_v2 import provenance
    old= json.loads((B/'manifest.json').read_bytes())
    frozen=json.loads((B/'freeze.json').read_bytes())
    old_config=json.loads((B/'execution_source_snapshot/configs/recovery_v2.json').read_bytes())
    with sqlite3.connect(ROOT/old_config['database'])as db:
        assert db.execute('SELECT COUNT(*)FROM requests WHERE primary_unit=1').fetchone()[0]==0
    p=provenance()
    questions,excluded=candidate_inputs()
    new=make_manifest(questions,excluded,p,frozen['git_commit'])
    assert new['requests']==old['requests'],'Assignment or cohort change is prohibited'
    assert new['seed']==old['seed']and len(new['requests'])==4000
    identity=copy.deepcopy(frozen)
    identity.update(provenance=p,manifest_hash=new['manifest_hash'],execution_sources=sources(),recovery_protocol=C,
        previous_manifest_hash=old['manifest_hash'],runtime_amendment=read('configs/backend_memory_v2.json'))
    if register:
        s=Store(ROOT/C['database'],p)
        try:
            s.register_manifest(new)
            with s.db()as db:
                assert db.execute('SELECT COUNT(*)FROM requests WHERE primary_unit=1').fetchone()[0]==0
        finally:
            s.close()
    else:
        assert json.loads((D/'manifest.json').read_bytes())==new,'Source refresh must not change runtime identity or assignments'
        with sqlite3.connect(ROOT/C['database'])as db:
            assert db.execute('SELECT COUNT(*)FROM requests WHERE primary_unit=1').fetchone()[0]==0
        shutil.copyfile(D/'freeze.json',D/'amendments/freeze_before_source_refresh.json')
        shutil.copyfile(D/'execution_source_snapshot/scripts/final_v2.py',D/'amendments/final_v2_before_source_refresh.py')
    save(D/'manifest.json',new)
    save(D/'freeze.json',identity)
    for name in sources():
        target=D/'execution_source_snapshot'/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,target)
    save(D/'amendments/cache_cap_approved.json',dict(previous_manifest_hash=old['manifest_hash'],
        active_manifest_hash=new['manifest_hash'],assignment_rows_identical=True,primary_exposures_before_amendment=0,
        cache_max_MiB=512,scientific_parameters_unchanged=True,authorization=identity['runtime_amendment']))
    print(json.dumps(dict(amended=True,manifest_hash=new['manifest_hash'],assignment_rows_unchanged=True)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['preserve','apply','refresh_sources'])
    command=parser.parse_args().command
    if command=='refresh_sources':
        apply(register=False)
    else:
        globals()[command]()
