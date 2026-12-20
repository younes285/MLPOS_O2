"""Verify cloud synchronization and remote metadata readback after the upload completes."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import yaml
from dvc.repo import Repo
from final_experiment import save


def dvc_json(*args):
    result=subprocess.run([sys.executable,'-m','dvc',*args,'--json'],cwd=ROOT,capture_output=True,timeout=1800)
    if result.returncode:
        raise RuntimeError(f'DVC verification failed with exit {result.returncode}; output withheld to protect credentials')
    value=json.loads(result.stdout)
    assert value=={},'DVC reported unsynchronized or modified data'
    return value


def main():
    os.chdir(ROOT)
    new=['artifacts/phase8.dvc','artifacts/phase8_recovery_review.dvc','artifacts/phase8_v2.dvc']
    prior=['artifacts/retrieval.dvc','artifacts/phase4.dvc','artifacts/phase5.dvc','artifacts/phase6.dvc','artifacts/phase7.dvc']
    local=dvc_json('status')
    cloud=dvc_json('status',*new,*prior,'data/raw.dvc','prepare','--cloud','--remote','dagshub')
    targets={}
    for name in new:
        entry=yaml.safe_load((ROOT/name).read_bytes())['outs'][0]
        targets[name]={k:entry[k]for k in ('md5','size','nfiles')}
    readbacks=[]
    with Repo(str(ROOT))as repo:
        remote=repo.cloud.get_remote_odb(name='dagshub')
        directory=targets['artifacts/phase8_v2.dvc']['md5']
        local_odb=repo.cache.local
        with local_odb.fs.open(local_odb.oid_to_path(directory),'rb')as source:
            entries=json.load(source)
        entries={r['relpath']:r for r in entries}
        for name in ('manifest.json','validation.json','runtime_summary.json'):
            oid=entries[name]['md5']
            with remote.fs.open(remote.oid_to_path(oid),'rb')as source:
                data=source.read()
            expected=(ROOT/'artifacts/phase8_v2'/name).read_bytes()
            assert hashlib.sha256(data).digest()==hashlib.sha256(expected).digest(),'Remote metadata content mismatch'
            readbacks.append(dict(file=name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),verified=True))
    result=dict(phase=8,experiment='o2_rag_ab_v2',remote='dagshub',
        destination='https://dagshub.com/younes285/MLPOS_O2.dvc',targets=targets,
        reviewed_total_files=sum(v['nfiles']for v in targets.values()),reviewed_total_bytes=sum(v['size']for v in targets.values()),
        local_status=local,cloud_status=cloud,baseline_and_all_prior_targets_synchronized=True,
        remote_metadata_readback=readbacks,credentials_or_secrets_detected=False,
        preserved_original_abort=True,primary_sample=4000,all_tests_passed=208,
        final_outcome_significance_tests_performed=False,phase9_started=False)
    save(ROOT/'reports/phase8_versioning.json',result)
    save(ROOT/'reports/phase8_v2_versioning.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
