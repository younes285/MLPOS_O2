"""After the authorized primary run completes, validate local evidence. No uploads or Git writes."""
import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil
from filelock import FileLock

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'artifacts/phase8_v2'
FLAGS=subprocess.CREATE_NO_WINDOW if os.name=='nt'else 0


def stage(name):
    value=dict(stage=name,at=time.time())
    temporary=D/'finalization_status.tmp'
    temporary.write_text(json.dumps(value)+'\n',encoding='utf-8')
    os.replace(temporary,D/'finalization_status.json')
    print(json.dumps(value),flush=True)


def run(*args):
    subprocess.run([sys.executable,*args],cwd=ROOT,env=os.environ,creationflags=FLAGS,check=True)


def main():
    os.chdir(ROOT)
    os.environ['PYTHONPATH']=str(ROOT/'src')
    os.environ['O2_INTEGRATION']='1'
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    kernel=ctypes.windll.kernel32 if os.name=='nt'else None
    if kernel:
        kernel.SetThreadExecutionState(0x80000001)
    try:
        stage('WAITING_FOR_FIXED_HORIZON')
        deadline=time.monotonic()+72*3600
        while not(D/'complete.json').exists():
            if time.monotonic()>deadline:
                raise RuntimeError('No completed experiment within administrative window')
            time.sleep(10)
        assert json.loads((D/'complete.json').read_bytes())['n']==4000
        stage('OFFLINE_DESCRIPTIVE_EVALUATION')
        run('scripts/final_v2.py','evaluate')
        stage('SEPARATE_ZERO_COMPUTE_REPLAY')
        if not(D/'replay.json').exists():
            run('scripts/final_v2.py','replay')
        stage('INDEPENDENT_INTEGRITY_VERIFICATION')
        run('scripts/verify_v2.py')
        stage('RELEASE_IDLE_API_FOR_FINAL_TEST_HEADROOM')
        pid=int((ROOT/'.serving/v2_capped/service.pid').read_text().strip())
        if psutil.pid_exists(pid):
            owner=psutil.Process(pid)
            assert any('serve_v2.py'in part for part in owner.cmdline()),'Refusing to stop an unrelated process'
            subprocess.run(['taskkill.exe','/PID',str(pid),'/T','/F'],check=True,creationflags=FLAGS)
        stage('FULL_FINAL_UNIT_AND_REAL_INTEGRATION_TESTS')
        # Host and managed sessions can have different temp ownership/Git trust.
        # Keep both overrides process-scoped; never alter the global temp tree or Git config.
        os.environ['GIT_CONFIG_COUNT']='1'
        os.environ['GIT_CONFIG_KEY_0']='safe.directory'
        os.environ['GIT_CONFIG_VALUE_0']=ROOT.as_posix()
        temporary=ROOT/'.serving/v2_capped'/('pytest-final-'+str(time.time_ns()))
        run('-m','pytest','-q','--basetemp='+str(temporary),'--junitxml=artifacts/phase8_v2_final_tests.xml')
        shutil.copyfile(ROOT/'artifacts/phase8_v2_final_tests.xml',D/'tests.xml')
        stage('FINAL_DESCRIPTIVE_REPORT')
        run('scripts/report_v2.py')
        stage('SEPARATE_MLFLOW_TRACKING_AND_SNAPSHOT')
        run('scripts/track_v2.py')
        stage('LOCAL_VALIDATION_COMPLETE_PUBLICATION_PENDING')
    except Exception as error:
        stage('FAILED_'+type(error).__name__)
        raise
    finally:
        if kernel:
            kernel.SetThreadExecutionState(0x80000000)


if __name__=='__main__':
    with FileLock(str(ROOT/'.serving/v2_capped/finalizer.lock'),timeout=0):
        main()
