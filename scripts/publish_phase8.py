"""Guarded publication of the already validated Phase 8 result, after DVC synchronization."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil
from filelock import FileLock

ROOT=Path(__file__).resolve().parents[1]
STATE=ROOT/'.serving/v2_capped'
FLAGS=subprocess.CREATE_NO_WINDOW if os.name=='nt'else 0
EXPECTED_BASE='dad61673d4508436b7c95630687fa8a5305b238f'


def status(stage,**extra):
    result=dict(stage=stage,at=time.time(),**extra)
    (STATE/'publication.status.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result),flush=True)


def git(*args):
    author=json.loads((STATE/'publication_author.json').read_bytes())
    return subprocess.check_output(['git','-C',str(ROOT),'-c','safe.directory='+ROOT.as_posix(),
        '-c','user.name='+author['name'],'-c','user.email='+author['email'],
        '-c','credential.interactive=never',*args],cwd=ROOT,creationflags=FLAGS).decode().strip()


def python(*args):
    subprocess.run([sys.executable,*args],cwd=ROOT,env=os.environ,creationflags=FLAGS,check=True)


def main(upload_pid):
    os.chdir(ROOT)
    os.environ.update(PYTHONPATH=str(ROOT/'src'),DVC_NO_ANALYTICS='true',
        DVC_SITE_CACHE_DIR=str(ROOT/'.dvc-site-cache'),DVC_GLOBAL_CONFIG_DIR=str(ROOT/'.dvc-user-config'),
        DVC_SYSTEM_CONFIG_DIR=str(ROOT/'.dvc-system-config'),GIT_CONFIG_COUNT='1',
        GIT_CONFIG_KEY_0='safe.directory',GIT_CONFIG_VALUE_0=ROOT.as_posix())
    kernel=ctypes.windll.kernel32 if os.name=='nt'else None
    if kernel:
        kernel.SetThreadExecutionState(0x80000001)
    try:
        status('WAITING_FOR_APPROVED_DVC_UPLOAD',upload_pid=upload_pid)
        if psutil.pid_exists(upload_pid):
            process=psutil.Process(upload_pid)
            assert any('dvc'in arg for arg in process.cmdline()),'Refusing to wait on an unrelated process'
            code=process.wait(timeout=6*3600)
            if code not in (0,None):
                raise RuntimeError('DVC upload did not finish successfully')
        status('VERIFYING_CLOUD_AND_REMOTE_READBACK')
        python('scripts/verify_phase8_publication.py')
        proof=json.loads((ROOT/'reports/phase8_versioning.json').read_bytes())
        assert proof['cloud_status']=={}and proof['reviewed_total_files']==6528
        assert proof['primary_sample']==4000 and proof['all_tests_passed']==208
        assert git('remote','get-url','origin')=='https://github.com/younes285/MLPOS_O2.git'
        assert git('branch','--show-current')=='main'
        assert git('rev-parse','HEAD')==EXPECTED_BASE,'Local HEAD changed; manual review required'
        remote=git('ls-remote','origin','refs/heads/main').split()[0]
        assert remote==EXPECTED_BASE,'Remote advanced; preserve its changes and review manually'
        status('REVIEWING_FINAL_STAGED_PUBLICATION')
        git('add','reports/phase8_versioning.json','reports/phase8_v2_versioning.json')
        assert git('diff','--name-only')=='','Unstaged edits require review'
        python('scripts/review_publication.py','8','--staged')
        git('diff','--cached','--check')
        status('COMMITTING_VALIDATED_PHASE8')
        git('commit','-m','feat: execute final randomized RAG A/B experiment')
        head=git('rev-parse','HEAD')
        status('PUSHING_VALIDATED_PHASE8',commit=head)
        git('push','origin','main')
        observed=git('ls-remote','origin','refs/heads/main').split()[0]
        assert observed==head,'GitHub commit readback mismatch'
        assert git('status','--porcelain')=='','Working tree is not clean'
        status('COMPLETE',commit=head,remote_matches_local=True,working_tree_clean=True,
               dvc_synchronized=True,tests_passed=208,primary_completed=4000,phase9_started=False)
    except Exception as error:
        status('FAILED',error_type=type(error).__name__,reason=str(error))
        raise
    finally:
        if kernel:
            kernel.SetThreadExecutionState(0x80000000)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--wait-upload-pid',type=int,required=True)
    args=parser.parse_args()
    with FileLock(str(STATE/'publisher.lock'),timeout=0):
        main(args.wait_upload_pid)
