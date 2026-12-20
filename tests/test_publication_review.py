import json
from pathlib import Path
import sqlite3
import sys

import pytest

sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
import review_publication as scanner


def test_streaming_scan_hashes_and_sqlite_cells(tmp_path,monkeypatch):
    monkeypatch.setattr(scanner,'ROOT',tmp_path)
    path=tmp_path/'test.sqlite3'
    with sqlite3.connect(path)as db:
        db.execute('CREATE TABLE records(value TEXT)')
        db.execute('INSERT INTO records VALUES(?)',('safe experiment result',))
    result=scanner.review([path])
    assert result['files'][0]['sqlite_values_scanned']
    assert result['total_bytes']==path.stat().st_size


def test_credential_detection_across_read_boundary(tmp_path,monkeypatch):
    monkeypatch.setattr(scanner,'ROOT',tmp_path)
    path=tmp_path/'fixture.txt'
    synthetic=b'ghp_'+b'x'*35
    path.write_bytes(b'a'*(512*1024-10)+synthetic)
    with pytest.raises(ValueError,match='Credential scan failed'):
        scanner.review([path])


def test_configured_secret_match_uses_local_values_without_printing_them(tmp_path,monkeypatch):
    monkeypatch.setattr(scanner,'ROOT',tmp_path)
    (tmp_path/'.dvc').mkdir()
    (tmp_path/'.dvc/config.local').write_text('[remote]\npassword = synthetic_local_fixture_secret\n')
    path=tmp_path/'fixture.txt'
    path.write_text('synthetic_local_fixture_secret')
    with pytest.raises(ValueError)as error:
        scanner.review([path])
    assert 'synthetic_local_fixture_secret'not in str(error.value)
