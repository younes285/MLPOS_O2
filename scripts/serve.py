"""Loopback-only serving CLI. Inference loads corpus/configuration, never question splits."""
import hashlib
import json
from pathlib import Path
import urllib.request

from rag_data.serving import Store, Service, create_app, fingerprint

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_bytes())


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def provenance():
    import yaml
    authorization = read('configs/phase78_authorization.json')
    if sha(authorization['design_file']) != authorization['design_sha256']:
        raise ValueError('Approved design changed')
    if not all(authorization[k] for k in ('design_approved', 'guardrails_approved', 'final_sampling_authorized', 'final_inference_authorized')):
        raise ValueError('Execution is not authorized')
    design = yaml.safe_load((ROOT / authorization['design_file']).read_bytes())
    frozen = read(design['frozen_pipelines']['source'])
    for path, expected in frozen['pipeline_sources'].items():
        if sha(path) != expected:
            raise ValueError('Frozen pipeline changed: ' + path)
    import importlib.metadata
    if {p: importlib.metadata.version(p) for p in frozen['inference_dependencies']} != frozen['inference_dependencies']:
        raise ValueError('Frozen inference dependency changed')
    sources = ('src/rag_data/serving.py', 'scripts/serve.py', 'configs/serving.json', 'configs/phase78_authorization.json')
    return dict(schema_version=1, experiment_id=design['experiment_id'], salt=design['assignment']['assignment_salt'],
                design_sha256=authorization['design_sha256'], pipeline_fingerprint=frozen['pipeline_version'],
                model_digest=design['frozen_pipelines']['model_digest'],
                dataset_fingerprint=design['frozen_pipelines']['dataset_fingerprint'],
                serving_sources={p: sha(p) for p in sources}, assignment_version='sha256_u64_v1', cache_schema_version=1)


def json_get(url):
    with urllib.request.urlopen(url, timeout=5) as response:
        return json.load(response)


def dependencies():
    shared = read('configs/classic_rag.json')['llm']
    models = json_get(shared['url'] + '/api/tags')['models']
    if not any(m['name'] == shared['model'] and m['digest'] == shared['expected_digest'] for m in models):
        raise ValueError('Frozen Ollama model unavailable')
    selection = read('configs/selected_retriever.json')
    retrieval = read('configs/retrieval.json')
    collection = read('artifacts/retrieval/manifest.json')['collection']
    info = json_get('http://127.0.0.1:6333/collections/' + collection)['result']
    if info['points_count'] != 39449 or info['status'] != 'green':
        raise ValueError('Frozen Qdrant collection unavailable')
    return True


def make_service(database=None):
    from agentic_rag import build
    identity = provenance()
    dependencies()
    runners, _, _, _, _ = build()
    def execute(variant, question, question_id):
        return runners[variant].answer(question, question_id) if variant == 'B' else runners[variant].answer(question)
    config = read('configs/serving.json')
    return Service(Store(database or ROOT / config['database'], identity), execute, dependencies,
                   config['request_deadline_seconds'])


def app_factory():
    from contextlib import asynccontextmanager
    service = make_service()
    app = create_app(service)
    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            service.store.close()
    app.router.lifespan_context = lifespan
    return app


if __name__ == '__main__':
    import uvicorn
    config = read('configs/serving.json')
    uvicorn.run('serve:app_factory', factory=True, host=config['host'], port=config['port'], workers=1)
