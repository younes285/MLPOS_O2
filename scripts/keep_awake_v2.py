"""Temporary process-scoped sleep prevention for the authorized long run; restores on exit."""
import ctypes
import json
from pathlib import Path
import time

import psutil

ROOT=Path(__file__).resolve().parents[1]


def main():
    pid=int((ROOT/'.serving/v2_capped/runner.pid').read_text().strip())
    process=psutil.Process(pid)
    created=process.create_time()
    kernel=ctypes.windll.kernel32
    result=kernel.SetThreadExecutionState(0x80000001)
    if not result:
        raise OSError('Could not request temporary system awake state')
    print(json.dumps(dict(temporary_system_awake=True,runner_pid=pid,display_required=False)),flush=True)
    try:
        while psutil.pid_exists(pid)and process.create_time()==created:
            time.sleep(10)
    finally:
        kernel.SetThreadExecutionState(0x80000000)
        print('Temporary awake request released',flush=True)


if __name__=='__main__':
    main()
