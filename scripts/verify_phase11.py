"""Read-only Phase 11 integrity check: historical artifacts, frozen sources and fingerprints.

Needs the DVC-restored workspace. Reads only; writes reports/phase11_verification.json.
No inference, no DVC network access and no change to historical evidence.
"""
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
import yaml  # noqa: E402
from final_experiment import save  # noqa: E402
from pilot_support import verify_inputs  # noqa: E402


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as source:
        while chunk := source.read(1024 * 1024):
            value.update(chunk)
    return value.hexdigest()


def read(name):
    return json.loads((ROOT / name).read_bytes())


def check_hashes(mapping, label):
    for path, expected in mapping.items():
        if sha(ROOT / path) != expected:
            raise ValueError(f'{label} changed: {path}')
    return len(mapping)


def main():
    artifacts = 0
    for name in ('phase8_v1_publication_payload_review.json', 'phase8_recovery_review_payload_review.json',
                 'phase8_v2_payload_review.json'):
        artifacts += check_hashes({e['path']: e['sha256'] for e in read('reports/' + name)['files']},
                                  'Historical artifact')
    summary = read('reports/phase8_v2_summary.json')
    design = yaml.safe_load((ROOT / 'configs/ab_experiment.yaml').read_bytes())
    authorization = read('configs/phase78_authorization.json')
    result = dict(
        phase=11,
        historical_artifacts_verified=artifacts,
        frozen_execution_sources=check_hashes(summary['freeze']['execution_sources'], 'Frozen execution source'),
        shared_closure_sources=check_hashes(read('reports/phase8_publication_preflight.json')
                                            ['shared_source_closure_hashes'], 'Shared pipeline source'),
        frozen_pipeline_sources=check_hashes(read('reports/phase5_frozen_configurations.json')['pipeline_sources'],
                                             'Frozen pipeline source'),
        approved_design_unchanged=check_hashes({authorization['design_file']: authorization['design_sha256']},
                                               'Approved design') == 1,
        statistical_analysis_plan_unchanged=check_hashes(
            {'reports/phase6_statistical_analysis_plan.json':
             read('reports/phase9_final_analysis.json')['source_sha256']
             ['reports/phase6_statistical_analysis_plan.json']}, 'Statistical analysis plan') == 1)
    inputs = verify_inputs()
    if inputs != summary['freeze']['inputs']:
        raise ValueError('Dataset/embedding provenance changed')
    result.update(dataset_fingerprint=inputs['dataset_sha256'],
                  dataset_and_embedding_files_verified=sorted(inputs['checked_sha256']))
    expected_digest = design['frozen_pipelines']['model_digest']
    model = read('configs/classic_rag.json')['llm']['model']
    try:
        with urllib.request.urlopen('http://127.0.0.1:11434/api/tags', timeout=3) as response:
            tags = {m['name']: m['digest'] for m in json.load(response)['models']}
        result['ollama_model_digest_matches'] = tags.get(model) == expected_digest
    except OSError:
        result['ollama_model_digest_matches'] = 'ollama_not_running'
    if result['ollama_model_digest_matches'] is False:
        raise ValueError('Installed Ollama model digest differs from the frozen digest')
    result.update(model=model, model_digest=expected_digest, inference_performed=False,
                  historical_evidence_modified=False)
    save(ROOT / 'reports/phase11_verification.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
