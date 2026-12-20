"""Generate the final descriptive comparison from existing aggregated results only."""
import hashlib
import json
from pathlib import Path
import sys
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from rag_data.final_analysis import compare


def main():
    paths=['reports/phase8_v2_summary.json','configs/ab_experiment.yaml','reports/phase6_statistical_analysis_plan.json']
    raw=[(ROOT/p).read_bytes() for p in paths]
    result=compare(json.loads(raw[0]),yaml.safe_load(raw[1]),json.loads(raw[2]))
    result['source_sha256']={p:hashlib.sha256(data).hexdigest() for p,data in zip(paths,raw)}
    (ROOT/'reports/phase9_final_analysis.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(decision=result['decision'],evidence=result['evidence'],differences=result['differences'])))


if __name__=='__main__':
    main()
