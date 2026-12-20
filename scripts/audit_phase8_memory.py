"""Passive memory/log diagnostics; no generation, process changes, or experiment traffic."""
import json
from pathlib import Path
import re
import time

import psutil

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/phase8_recovery_review'


def main():
    window=re.compile(r'2026[-/]12[-/]20[T ](?:14|16):(?:3[0-9]|4[0-5])')
    keyword=re.compile(r'oom|out.of.memory|alloc|memory|cache|kv.buffer',re.I)
    logs=[]
    for name in ('server.log','server-1.log','server-2.log','app.log'):
        path=Path('C:/Users/mosta/AppData/Local/Ollama')/name
        if not path.exists():
            logs.append(dict(log=name,exists=False))
            continue
        try:
            lines=path.read_text(errors='replace').splitlines()
        except OSError as error:
            logs.append(dict(log=name,exists=True,error=type(error).__name__))
            continue
        selected=[line for line in lines if window.search(line)]
        memories=[line for line in selected if keyword.search(line)]
        sanitized=[]
        for line in memories:
            sanitized.append(dict(timestamp=window.search(line).group(),
                categories=[k for k in ('memory','alloc','cache','kv','oom')if k in line.lower()],
                numeric_named_fields=re.findall(r'\b([a-zA-Z_][a-zA-Z0-9_.-]*)=("[0-9.]+ [KMG]i?B"|[0-9.]+(?:[KMG]i?B)?)',line),
                memory_values=re.findall(r'(\d+(?:\.\d+)?)\s*(GiB|MiB|KiB|GB|MB|KB)\b',line)))
        logs.append(dict(log=name,exists=True,bytes=path.stat().st_size,window_lines=len(selected),
            memory_keyword_lines=len(memories),oom_keyword_lines=sum(bool(re.search(r'out.of.memory|\boom\b',line,re.I))for line in selected),
            sanitized_memory_events=sanitized[:100]))
    snapshots=[]
    for index in range(3):
        ram=psutil.virtual_memory()
        processes=[]
        for process in psutil.process_iter(['pid','name']):
            try:
                info=process.memory_info()
                if process.info['name'].lower()in ('python.exe','llama-server.exe','vmmem','vmmemwsl','memory compression'):
                    processes.append(dict(**process.info,rss_bytes=info.rss,vms_bytes=info.vms))
            except(psutil.Error,OSError):
                pass
        snapshots.append(dict(timestamp=time.time(),available_ram_bytes=ram.available,total_ram_bytes=ram.total,
                              processes=processes))
        if index<2:
            time.sleep(5)
    result=dict(log_audit=logs,current_passive_snapshots=snapshots,new_inference_calls=0,
                retrospective_limit='Current snapshots cannot identify historical per-process allocation causally')
    OUT.mkdir(exist_ok=True)
    (OUT/'passive_memory_and_daemon_logs.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(logs=[{k:v for k,v in r.items()if k!='sanitized_memory_events'}for r in logs],
                         available_ram_bytes=[r['available_ram_bytes']for r in snapshots],new_inference_calls=0),indent=2))


if __name__=='__main__':
    main()
