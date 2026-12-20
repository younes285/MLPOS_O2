"""Real hand-written serving smoke, isolated from the frozen primary manifest."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from final_experiment import BASE, DIRECTORY, load_frozen, post, save, resource
from rag_data.serving import assign, fingerprint
from serve import dependencies, json_get


def main():
    manifest, frozen, _ = load_frozen()
    dependencies()
    assert json_get(BASE + '/ready')['status'] == 'ready'
    assert json_get(BASE + '/experiment')['serving_fingerprint'] == fingerprint(frozen['provenance'])
    records = []
    for i in range(3):
        for variant in ('AB' if i % 2 == 0 else 'BA'):
            user = next(f'phase8-smoke-user-{n}' for n in range(100) if assign(f'phase8-smoke-user-{n}',
                frozen['provenance']['experiment_id'], frozen['provenance']['salt']) == variant)
            body = dict(request_id=f'phase8-smoke-{variant}-{i}', user_id=user,
                        question_id=f'phase8-handwritten-jaws-{variant}-{i}', question='Who directed the film Jaws?')
            response = post(body)
            assert response['status'] == 'answered' and response['variant'] == variant and not response['primary']
            records.append(response)
            if i == 2:
                replay = post({**body, 'request_id':body['request_id']+'-replay'})
                assert replay['cache_hit'] and replay['total_tokens'] == replay['llm_calls'] == replay['retrieval_calls'] == 0
                assert replay['original'] == response['original']
                records.append(replay)
    snapshot = resource()
    assert snapshot['ram_available_bytes'] >= 512 * 2**20 and snapshot['disk_free_bytes'] >= 2 * 2**30
    save(DIRECTORY / 'api_smoke.json', dict(handwritten_only=True, primary_exposures=0,
        manifest_hash=manifest['manifest_hash'], both_variants_answered=True, replay_zero_compute=True,
        records=records, resources_after_model_load=snapshot))
    print('Frozen manifest, live API provenance, both pipelines, zero-compute replay and loaded resources verified', flush=True)
    print(snapshot, flush=True)


if __name__ == '__main__':
    main()
