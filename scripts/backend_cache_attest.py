"""Record only whitelisted backend environment and identity; never expose other env values."""
import argparse
import hashlib
import json
from pathlib import Path

import psutil

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('pid',type=int)
    args=parser.parse_args()
    process=psutil.Process(args.pid)
    assert process.name().lower()=='ollama.exe'
    assert process.environ().get('LLAMA_ARG_CACHE_RAM')=='512','Frontend did not inherit the approved cache cap'
    children=[]
    for child in process.children(recursive=True):
        if child.name().lower()=='llama-server.exe':
            assert child.environ().get('LLAMA_ARG_CACHE_RAM')=='512','Model worker did not inherit the approved cap'
            command=child.cmdline()
            for flag in ('--cache-ram','-cram'):
                if flag in command:
                    assert command[command.index(flag)+1]=='512','CLI overrides approved cache cap'
            children.append(dict(pid=child.pid,cache_environment_verified=True,rss_bytes=child.memory_info().rss,
                                 private_commit_bytes=child.memory_info().vms))
    info=dict(server_pid=process.pid,server_start_time=process.create_time(),verified_cache_max_MiB=512,
        frontend_environment_verified=True,model_workers=children,
        executable_sha256=hashlib.sha256(Path(process.exe()).read_bytes()).hexdigest())
    path=ROOT/'.serving/v2_capped/backend_cap_runtime.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(info,indent=2))


if __name__=='__main__':
    main()
