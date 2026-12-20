"""Review a concrete artifact/staged payload without printing local secret values."""
import argparse
import configparser
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def review(paths):
    config = configparser.RawConfigParser()
    config.read(ROOT / '.dvc/config.local')
    secret_values = [v.encode() for section in config.sections() for key, v in config.items(section)
                     if any(word in key.lower() for word in ('password', 'token', 'secret', 'credential')) and len(v) >= 8]
    patterns = [rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',
                rb'gh[pousr]_[A-Za-z0-9]{30,}', rb'github_pat_[A-Za-z0-9_]{30,}',
                rb'AKIA[A-Z0-9]{16}', rb'hf_[A-Za-z0-9]{30,}']
    files = []
    for path in sorted(set(paths)):
        data = path.read_bytes()
        payload = data
        sqlite_checked = False
        if data.startswith(b'SQLite format 3'):
            with sqlite3.connect(path) as db:
                if db.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                    raise ValueError('SQLite integrity failure: ' + path.name)
                payload += '\n'.join(db.iterdump()).encode()
                sqlite_checked = True
        if any(re.search(pattern, payload) for pattern in patterns) or any(value in payload for value in secret_values):
            raise ValueError('Credential scan failed for ' + path.name + '; values withheld')
        files.append(dict(path=path.relative_to(ROOT).as_posix(), bytes=len(data),
                          sha256=hashlib.sha256(data).hexdigest(), sqlite_values_scanned=sqlite_checked))
    return dict(files=files, file_count=len(files), total_bytes=sum(f['bytes'] for f in files),
                credential_patterns_found=False, configured_local_auth_values_found=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', type=int, choices=[7, 8])
    parser.add_argument('--staged', action='store_true')
    args = parser.parse_args()
    if args.staged:
        names = subprocess.check_output(['git', '-C', str(ROOT), 'diff', '--cached', '--name-only', '--diff-filter=ACMR']).decode().splitlines()
        forbidden = ('AGENTS.md', 'MEMORY.md', '.env', '.dvc/config.local')
        if any(name in forbidden or name.startswith(('.serving/', '.mlflow/', '.model-cache/', 'data/')) or
               name.startswith('artifacts/') and not name.endswith('.dvc') for name in names):
            raise ValueError('Forbidden staged publication path')
        paths = [ROOT / name for name in names]
    else:
        paths = [p for p in (ROOT / f'artifacts/phase{args.phase}').rglob('*') if p.is_file()]
    result = review(paths)
    result['destination'] = 'https://dagshub.com/younes285/MLPOS_O2.dvc' if not args.staged else 'https://github.com/younes285/MLPOS_O2'
    result['phase'] = args.phase
    target = ROOT / f'reports/phase{args.phase}_' / 'unused'
    if not args.staged:
        (ROOT / f'reports/phase{args.phase}_payload_review.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'files'}))
