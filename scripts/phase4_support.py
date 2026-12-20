"""Phase 4 provenance, interrupted-log recovery and standalone trajectory records."""
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
import platform
import time

from classic_rag import ROOT, read
from rag_data.retrieval import sha

EVALUATOR_VERSION = 'phase4_paired_v2'
SOURCES = ('configs/classic_rag.json', 'configs/agentic_rag.json',
           'configs/prompts/classic_rag_v1.json', 'configs/prompts/agentic_rag_v1.json',
           'configs/selected_retriever.json', 'configs/retrieval.json',
           'src/rag_data/classic.py', 'src/rag_data/agentic.py', 'src/rag_data/retrieval.py',
           'src/rag_data/answer_eval.py', 'scripts/classic_rag.py', 'scripts/retrieval_pipeline.py',
           'scripts/agentic_rag.py', 'scripts/phase4_support.py', 'pyproject.toml', 'uv.lock')


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def verify_artifacts():
    """Only hash files; never parse pilot/candidate questions or feed them to a model."""
    fingerprints = read('reports/dataset_summary.json')['fingerprints']
    verified = {}
    for name, expected in fingerprints.items():
        if name == 'dataset_sha256':
            continue
        path = 'data/raw/validation-00000-of-00001.parquet' if name == 'raw_sha256' else 'data/processed/' + name
        verified[name] = sha(ROOT / path)
        if verified[name] != expected:
            raise ValueError(f'Dataset fingerprint changed: {name}')
    manifest = read('artifacts/retrieval/manifest.json')
    for name, key in (('chunks.json', 'chunks_sha256'), ('embeddings.npy', 'vectors_sha256')):
        verified[name] = sha(ROOT / 'artifacts/retrieval' / name)
        if verified[name] != manifest[key]:
            raise ValueError(f'Embedding artifact fingerprint changed: {name}')
    verified['manifest.json'] = sha(ROOT / 'artifacts/retrieval/manifest.json')
    if verified['manifest.json'] != read('reports/phase2_versioning.json')['manifest_sha256']:
        raise ValueError('Embedding manifest changed')
    return fingerprints, verified


def make_identity(llm, retrieval):
    fingerprints, artifacts = verify_artifacts()
    return {'schema_version': 2, 'evaluator_version': EVALUATOR_VERSION,
            'sources': {name: sha(ROOT / name) for name in SOURCES},
            'model_digest': llm['digest'], 'runtime_version': llm['runtime_version'],
            'model_details': llm['details'], 'collection': retrieval['collection'],
            'dataset_sha256': fingerprints['dataset_sha256'], 'development_sha256': fingerprints['development.json'],
            'artifact_sha256': artifacts, 'agent_config': read('configs/agentic_rag.json'),
            'retriever_config': read('configs/retrieval.json'), 'selected_retriever': read('configs/selected_retriever.json'),
            'resolution_rule': 'EM == 1 or F1 >= 0.8',
            'hardware': retrieval['encoder_hardware'], 'python': platform.python_version(),
            'dependencies': {p: importlib.metadata.version(p) for p in (
                'torch', 'transformers', 'sentence-transformers', 'qdrant-client', 'numpy', 'rank-bm25')},
            'measurement_policy': '3 warmups per variant; sequential paired AB/BA by development row; no retries'}


def resource_snapshot():
    # Available RAM is observational and excluded from the resume compatibility identity.
    import psutil
    ram = psutil.virtual_memory()
    return {'utc': utc_now(), 'ram_total_bytes': ram.total, 'ram_available_bytes': ram.available,
            'cpu_percent': psutil.cpu_percent(), 'pid': os.getpid()}


def resume_records(path, identity, questions):
    """Reject incompatible/duplicate/corrupt records. Preserve a torn final line separately."""
    if not path.exists():
        return {}
    expected_key = digest(identity)
    question_text = {q['question_id']: q['question'] for q in questions}
    done, prefix = {}, b''
    lines = path.read_bytes().splitlines(keepends=True)
    for number, line in enumerate(lines):
        try:
            record = json.loads(line)
        except (ValueError, UnicodeDecodeError) as error:
            if number != len(lines) - 1 or line.endswith(b'\n'):
                raise ValueError('Corrupt evaluation log; only an interrupted final line can be recovered') from error
            backup = path.with_name(path.name + f'.interrupted_{time.time_ns()}')
            backup.write_bytes(line)
            path.write_bytes(prefix)  # Complete request results are preserved byte for byte.
            break
        if not isinstance(record, dict) or record.get('run_key') != expected_key or record.get('identity') != identity:
            raise ValueError('Saved results belong to an incompatible configuration or evaluator')
        pair = record.get('variant'), record.get('question_id')
        if pair[0] not in ('A', 'B') or pair[1] not in question_text or pair in done:
            raise ValueError('Unexpected or duplicate evaluation record')
        result = record.get('result')
        if not isinstance(result, dict) or result.get('question') != question_text[pair[1]]:
            raise ValueError('Saved result question does not match the development split')
        if not {'status', 'answer', 'citations', 'retrieval_calls', 'llm_calls', 'total_tokens',
                'end_to_end_latency_ms'} <= result.keys():
            raise ValueError('Saved result does not satisfy response contract')
        done[pair] = result
        prefix += line
    if prefix and not prefix.endswith(b'\n'):
        with path.open('ab') as log:
            log.write(b'\n')
    return done


def trajectory_summary(result, run_key):
    """A standalone request with normalized result, totals, termination and all observable steps."""
    return {'record_type': 'request_summary', 'schema_version': 2, 'run_key': run_key,
            **{k: v for k, v in result.items() if k != 'raw_output'}}
