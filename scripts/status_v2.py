"""Operational progress only. No access to predictions, ground truth, EM/F1 or outcome tests."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'artifacts/phase8_v2'


def main():
    state=json.loads((D/'checkpoint.json').read_bytes())
    last_file=ROOT/'.serving/v2_capped/user_progress_last.txt'
    last=int(last_file.read_text().strip())if last_file.exists()else 0
    milestones=[]
    if(D/'progress.jsonl').exists():
        for line in (D/'progress.jsonl').read_text().splitlines():
            try:
                p=json.loads(line)
            except ValueError:
                continue
            if p['completed']>last:
                milestones.append(dict(completed=p['completed'],remaining=p['remaining'],
                    eta_minutes=round(p['estimated_remaining_seconds']/60,1),
                    throughput=round(p['session_throughput'],3),failures=p['operational_failures'],
                    cache_hits=p['primary_cache_hits'],ram_GiB=round(p['resources']['ram_available_bytes']/2**30,2)))
    current=dict(state=state['state'],completed=state['completed'],remaining=state['remaining'],
        eta_minutes=round(state.get('estimated_remaining_seconds',0)/60,1),
        failures=state.get('operational_failures',0),cache_hits=state.get('primary_cache_hits',0),
        ram_GiB=round(state.get('resources',{}).get('ram_available_bytes',0)/2**30,2))
    print(json.dumps(dict(unreported_milestones=milestones,current=current)))


if __name__=='__main__':
    main()
