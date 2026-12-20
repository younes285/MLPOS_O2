"""Read-only historical Prometheus exposition plus live health probes; no inference."""
import math
import urllib.request


def render(summary, health):
    lines=[]
    mapping={'assigned':'requests','resolution_rate':'resolution_rate','mean_latency_ms':'latency_mean_ms',
        'p95_latency_ms':'latency_p95_ms','mean_total_tokens':'tokens_mean','total_tokens':'tokens_total_observed',
        'error_rate':'operational_error_rate','exact_match':'exact_match','mean_f1':'f1',
        'refusal_rate':'refusal_rate','invalid_output_rate':'invalid_output_rate','budget_violations':'budget_violations'}
    for field,name in mapping.items():
        metric='o2_historical_'+name
        lines += [f'# HELP {metric} Frozen descriptive experiment value, not live traffic.',f'# TYPE {metric} gauge']
        for variant in ('A','B'):
            for population in ('all','bridge','comparison'):
                value=summary['metrics'][variant][population][field]
                if value is None:
                    continue
                if not math.isfinite(value):
                    raise ValueError('Nonfinite historical metric')
                lines.append(f'{metric}{{experiment="o2_rag_ab_v2",variant="{variant}",population="{population}"}} {value}')
    lines += ['# HELP o2_live_service_up Current health endpoint reachability, independent of experimental results.',
        '# TYPE o2_live_service_up gauge']
    for service,up in sorted(health.items()):
        if service not in ('api','qdrant','ollama') or up not in (0,1):
            raise ValueError('Unexpected live health label/value')
        lines.append(f'o2_live_service_up{{service="{service}"}} {up}')
    return '\n'.join(lines)+'\n'


def probe():
    result={}
    for name,url in [('api','http://127.0.0.1:8001/health'),
        ('qdrant','http://127.0.0.1:6333/readyz'),('ollama','http://127.0.0.1:11434/api/tags')]:
        try:
            with urllib.request.urlopen(url,timeout=1) as response:
                result[name]=int(response.status==200)
        except (OSError,ValueError):
            result[name]=0
    return result
