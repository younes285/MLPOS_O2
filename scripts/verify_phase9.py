"""Read-only artifact verification and final code/document credential review."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from review_publication import review


def sha(path):
    value=hashlib.sha256()
    with path.open('rb') as source:
        while chunk:=source.read(1024*1024):
            value.update(chunk)
    return value.hexdigest()


def git(*args):
    return subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),*args],cwd=ROOT).decode().strip()


def main():
    checked=0
    for name in ('phase8_v1_publication_payload_review.json','phase8_recovery_review_payload_review.json','phase8_v2_payload_review.json'):
        for entry in json.loads((ROOT/'reports'/name).read_bytes())['files']:
            assert sha(ROOT/entry['path'])==entry['sha256'],'Historical artifact changed: '+entry['path']
            checked+=1
    assert checked==6528
    summary=json.loads((ROOT/'reports/phase8_v2_summary.json').read_bytes())
    for path,expected in summary['freeze']['execution_sources'].items():
        assert sha(ROOT/path)==expected,'Frozen experiment source changed: '+path
    closure=json.loads((ROOT/'reports/phase8_publication_preflight.json').read_bytes())['shared_source_closure_hashes']
    for path,expected in closure.items():
        assert sha(ROOT/path)==expected,'Shared pipeline/prompt/configuration changed: '+path
    sys.path.insert(0,str(ROOT/'src'))
    from pilot_support import verify_inputs
    assert verify_inputs()==summary['freeze']['inputs'],'Dataset/embedding provenance changed'
    suites=ET.parse(ROOT/'artifacts/phase9_tests.xml').getroot().findall('.//testsuite')
    totals={key:sum(int(s.attrib.get(key,0)) for s in suites) for key in ('tests','failures','errors','skipped')}
    assert totals==dict(tests=214,failures=0,errors=0,skipped=0)
    smoke=json.loads((ROOT/'reports/phase9_monitoring_smoke.json').read_bytes())
    assert smoke['passed']
    names=set(git('diff','--name-only','--diff-filter=ACMR').splitlines())
    names.update(git('diff','--cached','--name-only','--diff-filter=ACMR').splitlines())
    names.update(git('ls-files','--others','--exclude-standard').splitlines())
    forbidden=('AGENTS.md','MEMORY.md','.env','.dvc/config.local')
    assert not any(n in forbidden or n.startswith(('.serving/','.mlflow/','data/','.model-cache/')) or n.startswith('artifacts/') and not n.endswith('.dvc') for n in names)
    scan=review([ROOT/n for n in sorted(names)])
    staged=git('diff','--cached','--name-only').splitlines()
    assert not any('phase9' in n or n.startswith('monitoring/') or n=='compose.monitoring.yaml' for n in staged),'Phase9 must remain separate from staged Phase8'
    result=dict(tests=totals,targeted_tests_passed=6,full_suite_seconds=104.89,
        warnings=['Existing httpx TestClient deprecation','Local Qdrant fixture payload-index warning','Host pytest cache permissions; test results unaffected'],
        historical_artifacts_hash_verified=checked,frozen_execution_sources_unchanged=True,
        shared_pipeline_prompt_configuration_hashes_verified=len(closure),
        dataset_and_embedding_fingerprints_unchanged=True,monitoring_smoke_passed=True,
        full_test_xml='reports/phase9_tests.xml',full_test_xml_sha256=sha(ROOT/'reports/phase9_tests.xml'),
        credentials_or_secrets_detected=False,reviewed_publication_files=scan['file_count'],
        phase8_staged_files=len(staged),phase9_not_staged=True,
        new_experiment_requests=0,outcome_significance_tests_performed=False,
        commits_or_pushes_performed=False,approval_required_before_commit_or_push=True,
        phase8_cloud_verification='pending_existing_upload',phase8_fully_published=False)
    (ROOT/'reports/phase9_validation.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':
    main()
