"""Review exact Phase 8 DVC payloads and shared source closure before publication."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from review_publication import review
from serve import read,sha
from final_v2 import D,load
from final_experiment import save
from pilot_support import verify_inputs


def main():
    m,f,_=load()
    assert read('artifacts/phase8_v2/validation.json')['all_checks_passed']
    assert read('reports/phase8_v2_tests.json')==dict(tests=208,failures=0,errors=0,skipped=0)
    assert verify_inputs()==f['inputs']
    closure={}
    prior=read('artifacts/phase8/freeze.json')
    for path,expected in prior['evaluator_sources'].items():
        assert sha(path)==expected
        closure[path]=expected
    pilot=read('reports/phase5_frozen_configurations.json')
    for path,expected in pilot['pipeline_sources'].items():
        assert sha(path)==expected
        closure[path]=expected
    for path,expected in pilot['evaluator_sources'].items():
        if path not in ('pyproject.toml','uv.lock'):
            assert sha(path)==expected
            closure[path]=expected
    assert {p:importlib.metadata.version(p)for p in pilot['inference_dependencies']}==pilot['inference_dependencies']
    closure.update(f['execution_sources'])
    for path,expected in closure.items():
        assert sha(path)==expected
    preservation=read('reports/phase8_recovery_preservation.json')
    archive=ROOT/preservation['archive']
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==preservation['archive_sha256']
    with zipfile.ZipFile(archive)as z:
        assert z.testzip()is None
        hashes=json.loads(z.read('PRESERVATION_MANIFEST.json'))
        assert all(hashlib.sha256(z.read(name)).hexdigest()==expected for name,expected in hashes.items())
    snapshot=read('artifacts/phase8_v2/mlflow_snapshot_manifest.json')
    assert all(hashlib.sha256((D/path).read_bytes()).hexdigest()==expected for path,expected in snapshot.items())
    with sqlite3.connect(D/'mlflow_snapshot/mlflow.db')as db:
        assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
        runs=db.execute('SELECT COUNT(*)FROM runs').fetchone()[0]
        assert runs==17
    save(ROOT/'reports/phase8_publication_preflight.json',dict(all_checks_passed=True,
        shared_source_closure_hashes=closure,core_dependencies=pilot['inference_dependencies'],
        dataset_and_embeddings_verified=True,source_configurations_unchanged=True,
        frozen_execution_sources_unchanged=True,prior_aborted_archive_verified=True,
        mlflow_snapshot_integrity='ok',mlflow_snapshot_files=len(snapshot),mlflow_runs=17,
        primary_sample=4000,tests_passed=208,final_outcome_significance_tests_performed=False))
    for target in ('phase8','phase8_recovery_review','phase8_v2'):
        paths=[p for p in (ROOT/'artifacts'/target).rglob('*')if p.is_file()]
        payload=review(paths)
        payload.update(target='artifacts/'+target+'.dvc',destination='https://dagshub.com/younes285/MLPOS_O2.dvc',
            authorization='Current explicit Phase8 execution request includes DVC synchronization and GitHub publication; original and amended experiments preserved')
        # Keep the original v1 review immutable; create a separate publication review.
        report='phase8_v1_publication_payload_review.json'if target=='phase8'else target+'_payload_review.json'
        save(ROOT/'reports'/report,payload)
        print(json.dumps({k:v for k,v in payload.items()if k!='files'}),flush=True)
    print('All source, model/dependency, dataset/embedding, archive, MLflow and credential checks passed',flush=True)


if __name__=='__main__':
    main()
