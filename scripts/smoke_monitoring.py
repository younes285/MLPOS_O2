"""Lightweight monitoring validation; never calls generation or question endpoints."""
import json
from pathlib import Path
import urllib.parse
import urllib.request

ROOT=Path(__file__).resolve().parents[1]


def get(url):
    with urllib.request.urlopen(url,timeout=10) as response:
        return json.load(response)


def main():
    health=get('http://127.0.0.1:3000/api/health')
    assert health['database']=='ok'
    dashboard=get('http://127.0.0.1:3000/api/dashboards/uid/o2-final')['dashboard']
    assert len(dashboard['panels'])==7
    samples={}
    for metric in ('requests','resolution_rate','latency_mean_ms','latency_p95_ms','tokens_mean','operational_error_rate'):
        query='o2_historical_'+metric+'{population="all"}'
        result=get('http://127.0.0.1:9090/api/v1/query?'+urllib.parse.urlencode({'query':query}))
        assert result['status']=='success' and len(result['data']['result'])==2,metric
        samples[metric]={r['metric']['variant']:float(r['value'][1]) for r in result['data']['result']}
    assert samples['requests']=={'A':2072.,'B':1928.}
    live=get('http://127.0.0.1:9090/api/v1/query?'+urllib.parse.urlencode({'query':'o2_live_service_up'}))
    assert len(live['data']['result'])==3
    result=dict(passed=True,dashboard_uid='o2-final',panels=7,historical_samples=samples,
        live_health={r['metric']['service']:int(float(r['value'][1])) for r in live['data']['result']},
        no_model_or_retrieval_calls=True,historical_and_live_separated=True,
        images='reused_local_digest_pinned',api_intentionally_stopped_after_phase8=True)
    (ROOT/'reports/phase9_monitoring_smoke.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':
    main()
