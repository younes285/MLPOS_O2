"""Real API smoke with hand-written questions only; no final split access."""
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from fastapi.testclient import TestClient
from rag_data.serving import assign, create_app
from serve import make_service, provenance
from pilot_support import verify_inputs
from phase4_support import resource_snapshot


def main():
    directory = ROOT / 'artifacts/phase7'
    directory.mkdir(parents=True, exist_ok=True)
    service = make_service(ROOT / '.serving/phase7_smoke.sqlite3')
    identity = provenance()
    records = []
    try:
        with TestClient(create_app(service)) as client:
            assert client.get('/health').status_code == client.get('/ready').status_code == 200
            for variant in 'AB':
                user = next(f'smoke-{i}' for i in range(100) if assign(f'smoke-{i}', identity['experiment_id'], identity['salt']) == variant)
                for i in range(3):
                    body = dict(request_id=f'phase7-{variant}-{i}', user_id=user,
                                question_id=f'handwritten-jaws-{variant}-{i}', question='Who directed the film Jaws?')
                    response = client.post('/questions', json=body)
                    assert response.status_code == 200, response.text
                    answer = response.json()
                    assert answer['variant'] == variant and answer['status'] == 'answered', answer
                    records.append(answer)
                    replay = client.post('/questions', json={**body, 'request_id': body['request_id'] + '-replay'}).json()
                    assert replay['cache_hit'] and replay['llm_calls'] == replay['total_tokens'] == 0
                    assert replay['original'] == answer['original']
                    records.append(replay)
        service.store.snapshot(directory / 'smoke.sqlite3')
    finally:
        service.store.close()
    # Restart is a real SQLite reopen; model execution must not be called.
    from rag_data.serving import Store, Service, Question
    reopened = Store(ROOT / '.serving/phase7_smoke.sqlite3', identity)
    try:
        def forbidden(*args):
            raise AssertionError('cache persistence triggered inference')
        replay = Service(reopened, forbidden).answer(Question.model_validate({**body, 'request_id': 'phase7-restarted-replay'}))
        assert replay['cache_hit'] and replay['llm_calls'] == replay['total_tokens'] == 0
        records.append(replay)
    finally:
        reopened.close()
    payload = dict(provenance=identity, records=records, resources=resource_snapshot(),
                   inputs=verify_inputs(), handwritten_only=True, candidate_content_opened=False,
                   both_variants_answered=True, replay_zero_compute=True, persistent_restart_verified=True)
    (directory / 'smoke.json').write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    summary = {k: v for k, v in payload.items() if k != 'records'}
    summary['original_latency_ms'] = {v: [r['original']['end_to_end_latency_ms'] for r in records if r['variant'] == v and not r['cache_hit']] for v in 'AB'}
    (ROOT / 'reports/phase7_smoke.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: summary[k] for k in ('both_variants_answered', 'replay_zero_compute', 'persistent_restart_verified', 'original_latency_ms')}))


if __name__ == '__main__':
    main()
