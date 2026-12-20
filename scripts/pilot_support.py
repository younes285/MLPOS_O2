"""Pilot-only data access, immutable pipeline freeze and descriptive paired analysis."""
from collections import Counter
import hashlib
import importlib.metadata
import json
import subprocess

import numpy as np

from classic_rag import ROOT, read, write
from agentic_rag import by_slice, compare, coverage, variant_metrics
from phase4_support import digest
from rag_data.answer_eval import score
from rag_data.retrieval import sha

PILOT_FILE = 'data/processed/pilot.json'
PIPELINE_SOURCES = ('configs/classic_rag.json', 'configs/agentic_rag.json',
                    'configs/prompts/classic_rag_v1.json', 'configs/prompts/agentic_rag_v1.json',
                    'configs/selected_retriever.json', 'configs/retrieval.json',
                    'src/rag_data/classic.py', 'src/rag_data/agentic.py', 'src/rag_data/retrieval.py',
                    'src/rag_data/answer_eval.py', 'scripts/classic_rag.py', 'scripts/retrieval_pipeline.py',
                    'scripts/agentic_rag.py', 'scripts/phase4_support.py')
EVALUATOR_SOURCES = ('scripts/pilot_support.py', 'scripts/offline_evaluation.py', 'scripts/mlflow_tracking.py',
                     'configs/offline_evaluation.json', 'pyproject.toml', 'uv.lock')


def git(*arguments):
    return subprocess.check_output(['git', '-C', str(ROOT), *arguments]).decode().strip()


def load_pilot(config, root=ROOT):
    """Only this exact file may provide evaluation questions. No CLI split/path override."""
    if config['pilot_file'] != PILOT_FILE:
        raise ValueError('Only the frozen pilot split is allowed')
    summary = json.loads((root / 'reports/dataset_summary.json').read_bytes())
    path = root / PILOT_FILE
    if sha(path) != summary['fingerprints']['pilot.json']:
        raise ValueError('Pilot split fingerprint changed')
    questions = json.loads(path.read_bytes())
    if len(questions) != 150 or Counter(q['type'] for q in questions) != {'bridge': 120, 'comparison': 30}:
        raise ValueError('Expected exactly 150 pilot questions: 120 bridge and 30 comparison')
    if len({q['question_id'] for q in questions}) != 150:
        raise ValueError('Duplicate pilot question IDs')
    return questions


def verify_inputs(root=ROOT):
    summary = json.loads((root / 'reports/dataset_summary.json').read_bytes())
    fingerprints = summary['fingerprints']
    # Do not open the candidate pool, even for hashing. Its approved SHA is carried
    # from the unchanged dataset manifest; baseline DVC integrity is checked separately.
    paths = {'pilot.json': PILOT_FILE, 'development.json': 'data/processed/development.json',
             'corpus.json': 'data/processed/corpus.json',
             'raw_sha256': 'data/raw/validation-00000-of-00001.parquet'}
    checked = {}
    for name, path in paths.items():
        checked[name] = sha(root / path)
        if checked[name] != fingerprints[name]:
            raise ValueError('Dataset fingerprint changed: ' + name)
    manifest = json.loads((root / 'artifacts/retrieval/manifest.json').read_bytes())
    for name, key in (('chunks.json', 'chunks_sha256'), ('embeddings.npy', 'vectors_sha256')):
        checked[name] = sha(root / 'artifacts/retrieval' / name)
        if checked[name] != manifest[key]:
            raise ValueError('Embedding fingerprint changed: ' + name)
    checked['manifest.json'] = sha(root / 'artifacts/retrieval/manifest.json')
    previous = json.loads((root / 'reports/phase2_versioning.json').read_bytes())
    if checked['manifest.json'] != previous['manifest_sha256']:
        raise ValueError('Embedding manifest changed')
    return {'dataset_sha256': fingerprints['dataset_sha256'], 'checked_sha256': checked,
            'candidate_sha256_from_approved_manifest': fingerprints['candidate_pool.json'],
            'candidate_content_opened': False}


def make_freeze(llm, retrieval, config):
    inputs = verify_inputs()
    sources = {name: sha(ROOT / name) for name in PIPELINE_SOURCES}
    approved = config['approved_pipeline_commit']
    for name in sources:
        blob = subprocess.check_output(['git', '-C', str(ROOT), 'show', f'{approved}:{name}'])
        # .gitattributes commits LF; a previously validated Windows checkout can
        # contain CRLF. Compare canonical Git text, but keep exact raw run hashes.
        actual = (ROOT / name).read_bytes().replace(b'\r\n', b'\n')
        if blob != actual:
            raise ValueError(f'Approved pipeline changed: {name}. Approval is required before pilot tuning/fixes.')
    old_dependencies = read('reports/phase4_evaluation.json')['identity']['dependencies']
    current_dependencies = {p: importlib.metadata.version(p) for p in old_dependencies}
    if current_dependencies != old_dependencies:
        raise ValueError('Frozen inference dependencies changed')
    shared, agent = read('configs/classic_rag.json'), read('configs/agentic_rag.json')
    if llm['digest'] != shared['llm']['expected_digest'] or retrieval['mode'] != 'hybrid' or retrieval['top_k'] != 8:
        raise ValueError('Pilot model or shared retriever differs from the approved pipeline')
    return {'schema_version': 1, 'split': 'pilot', 'evaluator_version': config['evaluator_version'],
            'approved_pipeline_commit': approved, 'pipeline_sources': sources,
            'pipeline_version': digest(sources), 'inputs': inputs,
            'evaluator_sources': {name: sha(ROOT / name) for name in EVALUATOR_SOURCES},
            'classic_config': shared, 'agent_config': agent, 'protocol': config,
            'model': {k: llm[k] for k in ('model', 'digest', 'runtime', 'runtime_version', 'details')},
            'retrieval': retrieval, 'inference_dependencies': current_dependencies,
            'mlflow_version': importlib.metadata.version('mlflow'),
            'resolution_rule': 'EM == 1 or F1 >= 0.8'}


def historical_hashes():
    names = git('ls-files', 'reports/phase1*', 'reports/phase2*', 'reports/phase3*', 'reports/phase4*',
                'artifacts/retrieval.dvc', 'artifacts/phase4.dvc').splitlines()
    names += [p.relative_to(ROOT).as_posix() for p in (ROOT / 'artifacts/phase4').rglob('*') if p.is_file()]
    return {name: sha(ROOT / name) for name in sorted(set(names))}


def distributions(rows):
    result = {}
    for key in ('end_to_end_latency_ms', 'total_tokens', 'input_tokens', 'output_tokens'):
        values = [r[key] for r in rows if r[key] is not None]
        result[key] = {'observed_n': len(values), 'values': [r[key] for r in rows],
                       **({name: float(np.percentile(values, percentile)) for name, percentile in (
                           ('min', 0), ('p25', 25), ('median', 50), ('p75', 75), ('p95', 95), ('max', 100))}
                          if values else {})}
    return result


def efficiency_delta(a, b):
    extra_resolved = b['resolved'] - a['resolved']
    extra_tokens = b['total_tokens'] - a['total_tokens']
    return {'additional_resolved': extra_resolved, 'additional_total_tokens': extra_tokens,
            'additional_tokens_per_additional_resolved': extra_tokens / extra_resolved if extra_resolved > 0 else None,
            'resolution_difference_pp': 100 * (b['resolution_rate'] - a['resolution_rate']),
            'mean_latency_difference_ms': b['end_to_end_latency_ms']['mean'] - a['end_to_end_latency_ms']['mean'],
            'mean_tokens_difference': b['mean_total_tokens'] - a['mean_total_tokens']}


def analyze(questions, done):
    if len(done) != 2 * len(questions):
        raise ValueError('Incomplete paired results')
    rows = {v: [] for v in 'AB'}
    for q in questions:
        for variant in 'AB':
            r = done[variant, q['question_id']]
            if r['question'] != q['question']:
                raise ValueError('Paired result question mismatch')
            rows[variant].append({**score(r, q), **coverage(r, q),
                                  'gold_document_ids': sorted({f['document_id'] for f in q['supporting_facts']})})
    metrics = {v: by_slice(variant_metrics, rows[v]) for v in 'AB'}
    paired = by_slice(compare, rows['A'], rows['B'])
    delta = {s: efficiency_delta(metrics['A'][s], metrics['B'][s]) for s in metrics['A']}
    recovered = 0
    for r in rows['B']:
        searches = [s['tool'] for s in r['trajectory'] if s['tool'] and s['tool']['status'] == 'ok']
        if len(searches) > 1:
            first = {d['document_id'] for d in searches[0]['results']}
            all_docs = {d['document_id'] for tool in searches for d in tool['results']}
            gold = set(r['gold_document_ids'])
            recovered += not gold <= first and gold <= all_docs
    return rows, {'metrics': metrics, 'comparison': paired, 'differences': delta,
                  'later_searches_recovered_full_support': recovered,
                  'phase6_inputs': {'descriptive_only': True,
                      'baseline_resolution': metrics['A']['all']['resolution_rate'],
                      'challenger_resolution': metrics['B']['all']['resolution_rate'],
                      'observed_effect_pp': delta['all']['resolution_difference_pp'],
                      'question_ids': [q['question_id'] for q in questions],
                      'distributions': {v: by_slice(distributions, rows[v]) for v in 'AB'},
                      'question_type_differences': delta}}
