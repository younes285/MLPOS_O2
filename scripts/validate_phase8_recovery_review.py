"""Verify proposal/evidence consistency without changing the experiment or calling models."""
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import yaml
from serve import read,sha,provenance


def main():
    proposal=read('reports/phase8_recovery_protocol_proposal.json')
    frozen=read('artifacts/phase8/freeze.json')
    original=yaml.safe_load((ROOT/'configs/ab_experiment.yaml').read_bytes())
    expected=proposal['unchanged_scientific_requirements']
    assert sha('configs/ab_experiment.yaml')==proposal['original_design_sha256']==frozen['provenance']['design_sha256']
    assert original['sample']['total']==expected['total_sample']==4000
    assert original['sample']['population_types']==expected['types']
    assert original['sample']['seed']==expected['sampling_seed']
    assert original['allocation']==expected['allocation']
    for key in ('alpha','target_power','practical_improvement'):
        assert original['primary'][key]==expected[key]
    assert original['primary']['metric']==expected['primary_metric']
    assert original['primary']['resolution_rule']==expected['resolution']
    assert provenance()==frozen['provenance']
    for path,value in frozen['evaluator_sources'].items():
        assert sha(path)==value
    history=read('artifacts/phase8/historical_preservation.json')
    for path,value in history.items():
        assert sha(path)==value
    payload=read('reports/phase8_payload_review.json')
    for entry in payload['files']:
        assert sha(entry['path'])==entry['sha256']
    preserved=read('reports/phase8_recovery_preservation.json')
    archive=ROOT/preserved['archive']
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==preserved['archive_sha256']
    with zipfile.ZipFile(archive)as saved:
        assert saved.testzip()is None
        hashes=json.loads(saved.read('PRESERVATION_MANIFEST.json'))
        for path,value in hashes.items():
            assert hashlib.sha256(saved.read(path)).hexdigest()==value
        assert sha('artifacts/phase8.dvc')==hashes['artifacts/phase8.dvc']
    with sqlite3.connect(ROOT/'.serving/requests.sqlite3')as db:
        assert db.execute('SELECT COUNT(*),COUNT(response)FROM requests WHERE primary_unit=1').fetchone()==(70,70)
        assert db.execute('SELECT COUNT(*)FROM manifest').fetchone()[0]==4000
    with sqlite3.connect(ROOT/'artifacts/phase8/mlflow_snapshot/mlflow.db')as db:
        count=db.execute("SELECT COUNT(*)FROM runs WHERE experiment_id=4 AND status='KILLED'").fetchone()[0]
        assert count==3
    assert not proposal['new_experiment_launched']and not proposal['launch_authorized_by_this_proposal']
    v2_manifest_exists=(ROOT/'artifacts/phase8_v2/manifest.json').exists()
    v2_exposures=0
    if v2_manifest_exists:
        v2_database=ROOT/read('configs/recovery_v2.json')['database']
        if v2_database.exists():
            with sqlite3.connect(v2_database)as db:
                v2_exposures=db.execute('SELECT COUNT(*)FROM requests WHERE primary_unit=1').fetchone()[0]
    result=dict(review_checks_passed=True,original_payload_files_unchanged=len(payload['files']),
        original_historical_files_unchanged=len(history),old_manifest_unchanged=True,
        original_scientific_design_and_pipeline_unchanged=True,original_DVC_pointer_unchanged=True,
        archive_checksums_verified=True,primary_assignments=70,primary_completions=70,
        previously_aborted_mlflow_runs_preserved=3,proposal_only=not v2_manifest_exists,new_primary_inference_calls=v2_exposures,
        new_experiment_or_manifest_created=v2_manifest_exists,new_statistical_tests_performed=False,
        scope='Original aborted v1 evidence remains unchanged; v2 manifest existence reported separately')
    (ROOT/'reports/phase8_recovery_review_validation.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
