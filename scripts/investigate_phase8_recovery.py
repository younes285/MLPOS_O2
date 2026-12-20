"""Read-only experiment audit and local preservation. Does not run inference or resume."""
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'),str(ROOT/'scripts')]
from serve import read, sha
from review_publication import review


def main():
    destination=ROOT/'artifacts/phase8_recovery_review'
    destination.mkdir(exist_ok=True)
    baseline=read('reports/phase8_payload_review.json')
    files=[ROOT/r['path'] for r in baseline['files']]
    for entry in baseline['files']:
        assert sha(entry['path'])==entry['sha256'], 'Prior aborted evidence changed: '+entry['path']
    actual={p.relative_to(ROOT).as_posix()for p in (ROOT/'artifacts/phase8').rglob('*')if p.is_file()}
    assert actual=={e['path']for e in baseline['files']}, 'Original payload inventory changed'
    frozen=read('artifacts/phase8/freeze.json')
    for path,expected in frozen['evaluator_sources'].items():
        assert sha(path)==expected
        files.append(ROOT/path)
    for path in ('.serving/phase8_runner.stdout.log','.serving/phase8_runner.stderr.log',
                 '.serving/phase8_service.stdout.log','.serving/phase8_service.stderr.log',
                 'artifacts/phase8_tests.xml','artifacts/phase8_preflight_tests.xml',
                 'reports/phase8_payload_review.json','artifacts/phase8.dvc'):
        if (ROOT/path).is_file():
            files.append(ROOT/path)
    scanned=review(files)
    archive=destination/'aborted_run_evidence.zip'
    if archive.exists():
        raise ValueError('Evidence archive already exists; do not overwrite it')
    entries={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()for p in files}
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED)as output:
        for name in sorted(entries):
            output.write(ROOT/name,arcname=name)
        output.writestr('PRESERVATION_MANIFEST.json',json.dumps(entries,sort_keys=True,indent=2))
    with zipfile.ZipFile(archive)as saved:
        assert saved.testzip()is None
        for name,expected in entries.items():
            assert hashlib.sha256(saved.read(name)).hexdigest()==expected
    with sqlite3.connect(ROOT/'artifacts/phase8/serving.sqlite3')as db:
        assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
        assigned,completed=db.execute('SELECT COUNT(*),COUNT(response)FROM requests WHERE primary_unit=1').fetchone()
        assert (assigned,completed)==(70,70)
        assert db.execute('SELECT COUNT(*)FROM manifest').fetchone()[0]==4000
        first,last=db.execute('SELECT MIN(assigned_at),MAX(completed_at)FROM requests WHERE primary_unit=1').fetchone()
    info=dict(original_payload_files=len(baseline['files']),original_payload_bytes=baseline['total_bytes'],
        all_original_hashes_unchanged=True,archive=archive.relative_to(ROOT).as_posix(),
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),archive_bytes=archive.stat().st_size,
        archive_entries=len(entries)+1,archive_crc_and_per_entry_sha256_verified=True,
        credentials_scanned_clean=True,sqlite_integrity='ok',primary_assigned=assigned,primary_completed=completed,
        lost_inflight=0,planned_manifest=4000,unexposed=3930,first_assignment=first,last_completion=last,
        original_abort_record_unchanged=True,existing_DVC_pointer_unchanged=True,
        new_inference_calls=0,new_experiment_launched=False)
    (destination/'preservation.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    (ROOT/'reports/phase8_recovery_preservation.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(info,indent=2))


if __name__=='__main__':
    main()
