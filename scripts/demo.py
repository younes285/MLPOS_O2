"""Live-demo helper. Reuses the real router, pipelines and assignment; adds no application features.

  health                 check every service the demo needs
  serve [--fresh]        real FastAPI router + both RAG variants on 127.0.0.1:8001, using a separate
                         demo database (.serving/demo); never the experiment's request store
  compare [--offline]    one development question through A and B (live, or recorded Phase 4 outputs)
  router                 sticky assignment: repeats, different users, allocation of 10,000 user IDs
  results                frozen 4,000-question results and the exploratory pre-registered tests

The demo question comes from the 50-question development split, never from the experiment sample.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
API = 'http://127.0.0.1:8001'
DEMO_DB = ROOT / '.serving/demo/requests.sqlite3'
QUESTION_ID = '5a749af055429979e28829b7'


def read(name):
    return json.loads((ROOT / name).read_bytes())


def get(url, timeout=3):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.status, response.read()


def post(path, body):
    request = urllib.request.Request(API + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=330) as response:
        return json.load(response)


def experiment():
    c = read('configs/recovery_v2.json')
    return c['experiment_id'], c['assignment_salt']


def user_for(variant, prefix='demo-user-'):
    from rag_data.serving import assign
    eid, salt = experiment()
    return next(f'{prefix}{i}' for i in range(1000) if assign(f'{prefix}{i}', eid, salt) == variant)


def question():
    rows = read('data/processed/development.json')
    return next(q for q in rows if q['question_id'] == QUESTION_ID)


def cmd_health(_):
    shared = read('configs/classic_rag.json')['llm']
    collection = read('artifacts/retrieval/manifest.json')['collection']

    def ollama():
        tags = json.loads(get('http://127.0.0.1:11434/api/tags')[1])['models']
        ok = any(m['name'] == shared['model'] and m['digest'] == shared['expected_digest'] for m in tags)
        return ok, f"{shared['model']} digest {'matches frozen' if ok else 'MISSING/CHANGED'}"

    def qdrant():
        info = json.loads(get(f'http://127.0.0.1:6333/collections/{collection}')[1])['result']
        return info['status'] == 'green' and info['points_count'] == 39449, f"{info['points_count']} points, {info['status']}"

    def prometheus():
        targets = json.loads(get('http://127.0.0.1:9090/api/v1/targets')[1])['data']['activeTargets']
        return all(t['health'] == 'up' for t in targets), ', '.join(f"{t['labels']['job']}={t['health']}" for t in targets)

    checks = [('API router :8001 /ready', lambda: (get(API + '/ready')[0] == 200, 'ready')),
              ('Qdrant :6333', qdrant), ('Ollama :11434', ollama),
              ('Metrics exporter :9108', lambda: (get('http://127.0.0.1:9108/health')[0] == 200, 'ok')),
              ('Prometheus :9090 targets', prometheus),
              ('Grafana :3000', lambda: (json.loads(get('http://127.0.0.1:3000/api/health')[1])['database'] == 'ok', 'database ok')),
              ('MLflow UI :5000', lambda: (get('http://127.0.0.1:5000/health')[0] == 200, 'ok'))]
    failed = 0
    for name, check in checks:
        try:
            ok, detail = check()
        except (OSError, ValueError, KeyError) as error:
            ok, detail = False, type(error).__name__
        failed += not ok
        print(f"{'OK  ' if ok else 'FAIL'} {name:28s} {detail}")
    print('All services healthy' if not failed else f'{failed} check(s) failed: see the fallback section of the runbook')


def cmd_serve(args):
    import uvicorn
    from agentic_rag import build
    from rag_data.serving import Service, Store, create_app
    from serve import dependencies
    from serve_v2 import provenance
    if args.fresh:
        for path in DEMO_DB.parent.glob('requests.sqlite3*'):
            path.unlink()
    identity = provenance()  # verifies frozen pipeline, design and dependency provenance
    dependencies()
    runners = build()[0]

    def execute(variant, text, question_id):
        return runners[variant].answer(text, question_id) if variant == 'B' else runners[variant].answer(text)
    store = Store(DEMO_DB, identity)
    service = Service(store, execute, dependencies, read('configs/recovery_v2.json')['request_deadline_seconds'])
    print(f'Demo router on {API} (database {DEMO_DB.relative_to(ROOT)}); Ctrl+C to stop', flush=True)
    try:
        uvicorn.run(create_app(service), host='127.0.0.1', port=8001, workers=1, log_level='warning')
    finally:
        store.close()


def show(label, r):
    o = r.get('original', r)
    print(f"\n== {label}")
    print(f"answer: {o['answer']!r}   status: {o['status']}")
    print(f"retrieval calls: {o['retrieval_calls']}   LLM calls: {o['llm_calls']}   "
          f"tokens: {o['total_tokens']}   latency: {o['end_to_end_latency_ms'] / 1000:.2f} s")
    for doc in o.get('supplied_documents', [])[:3]:
        print(f"  context {doc['citation_id']}: {doc.get('title', doc['document_id'][:16])}")
    for step in o.get('trajectory', []):
        tool = step.get('tool') or {}
        detail = f"query={step['query']!r} -> {tool.get('new_documents')} new docs" if step['action'] == 'search' else ''
        if step.get('action_status') == 'rejected':
            detail = f"query={step['query']!r}  [rejected by guard: {step.get('action_error')}]"
        print(f"  step {step['step']}: {step['action']} {detail}")


def cmd_compare(args):
    q = question()
    print(f"Question ({q['type']}, development split): {q['question']}\nGold answer: {q['answer']}")
    if args.offline:
        print('RECORDED Phase 4 development outputs (not live inference)')
        recorded = read('reports/phase4_predictions.json')['predictions']
        steps = [json.loads(line) for line in (ROOT / 'reports/phase4_trajectories.jsonl').open(encoding='utf-8')]
        a = next(r for r in recorded['A'] if r['question_id'] == QUESTION_ID)
        b = next(r for r in recorded['B'] if r['question_id'] == QUESTION_ID)
        b = {**b, 'trajectory': [s for s in steps if s['trajectory_id'] == b['trajectory_id']]}
        show('A  Classic RAG (recorded)', a)
        show('B  Agentic RAG (recorded)', b)
        return
    for variant, label in (('A', 'Classic RAG'), ('B', 'Agentic RAG')):
        user = user_for(variant)
        r = post('/questions', dict(request_id=f'demo-{variant}-{time.time_ns()}', user_id=user,
                                    question_id=q['question_id'], question=q['question']))
        replay = 'CACHE REPLAY of an earlier demo answer, no new inference' if r['cache_hit'] else 'live inference'
        show(f"{r['variant']}  {label}  (router assigned {user}; {replay})", r)


def cmd_router(_):
    from rag_data.serving import assign
    eid, salt = experiment()
    q = question()
    print(f'Experiment {eid}: variant = hash(user_id, salt) -> sticky, no state needed\n')
    for user in ['alice', 'alice', 'alice', 'bob', 'carol', 'dave']:
        r = post('/questions', dict(request_id=f'router-{user}-{time.time_ns()}', user_id=user,
                                    question_id=q['question_id'], question=q['question']))
        print(f"user={user:6s} -> variant {r['variant']}   cache_hit={r['cache_hit']}   "
              f"latency {r['end_to_end_latency_ms']:.0f} ms")
    counts = {'A': 0, 'B': 0}
    for i in range(10000):
        counts[assign(f'synthetic-user-{i}', eid, salt)] += 1
    print(f"\nAllocation of 10,000 synthetic user IDs (hash only, no requests): A={counts['A']} B={counts['B']}")
    print('Final experiment allocation (historical): A=2,072 B=1,928; SRM p=0.023 > 0.001, no anomaly')


def cmd_results(_):
    s = read('reports/phase9_final_analysis.json')
    x = read('reports/phase12_exploratory_statistics.json')
    print('HISTORICAL 4,000-question experiment (frozen, not live)\n')
    print(f"{'metric':24s}{'A Classic':>12s}{'B Agentic':>12s}")
    for key, label, scale, fmt in [('assigned', 'questions', 1, ',.0f'), ('resolution_rate', 'resolution %', 100, '.2f'),
                                   ('exact_match', 'exact match %', 100, '.2f'), ('mean_f1', 'mean F1', 1, '.4f'),
                                   ('mean_latency_ms', 'mean latency s', .001, '.3f'),
                                   ('p95_latency_ms', 'p95 latency s', .001, '.3f'),
                                   ('mean_total_tokens', 'mean tokens', 1, ',.0f'), ('error_rate', 'error rate %', 100, '.2f')]:
        a, b = s['arms']['A'][key] * scale, s['arms']['B'][key] * scale
        print(f"{label:24s}{a:>12{fmt}}{b:>12{fmt}}")
    p = x['primary_resolution_z_test']
    print(f"\nB - A resolution: {p['B_minus_A_pp']:+.2f} pp; exploratory z-test p={p['two_sided_p']:.2f}, "
          f"95% CI [{p['ci_B_minus_A_pp'][0]:+.2f}, {p['ci_B_minus_A_pp'][1]:+.2f}] pp (needed: >= +5 pp)")
    print(f"B/A latency {s['differences']['mean_latency_ratio']:.2f}x mean, "
          f"{s['guardrail_point_estimates']['all']['p95_latency_ratio']['observed']:.2f}x p95; "
          f"tokens {s['differences']['mean_tokens_ratio']:.2f}x")
    print(f"Decision: {s['decision']} ({x['status']}: descriptive-only after the original RAM abort)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('health')
    sub.add_parser('serve').add_argument('--fresh', action='store_true', help='delete only the demo database first')
    sub.add_parser('compare').add_argument('--offline', action='store_true')
    sub.add_parser('router')
    sub.add_parser('results')
    args = parser.parse_args()
    try:
        globals()['cmd_' + args.command](args)
    except urllib.error.URLError as error:
        sys.exit(f'Service unreachable ({error.reason}). Start it, or use the fallback in the runbook.')


if __name__ == '__main__':
    main()
