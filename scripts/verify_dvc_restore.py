"""Verify DVC synchronization and restore data using an independent empty cache."""
import argparse
import configparser
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from rag_data.prepare import SIZES, digest, require, validate_prepared


def check_fingerprints(root, expected):
    fingerprints = expected.copy()
    combined = fingerprints.pop('dataset_sha256')
    require(digest(fingerprints) == combined, 'Invalid combined dataset fingerprint')
    for name, checksum in fingerprints.items():
        relative = ('data/raw/validation-00000-of-00001.parquet'
                    if name == 'raw_sha256' else f'data/processed/{name}')
        require(hashlib.sha256((root / relative).read_bytes()).hexdigest() == checksum,
                f'Fingerprint mismatch: {relative}')
    questions = {name: json.loads((root / f'data/processed/{name}.json').read_bytes())
                 for name in SIZES}
    corpus = json.loads((root / 'data/processed/corpus.json').read_bytes())
    coverage = validate_prepared(questions, corpus)
    return {'files_verified': len(fingerprints), 'dataset_sha256': combined,
            'questions': sum(map(len, questions.values())), 'corpus_documents': len(corpus),
            'supporting_coverage': coverage}


def run_dvc(root, env, *args, json_output=False):
    # Capture output so authentication errors cannot expose local configuration values.
    result = subprocess.run([sys.executable, '-m', 'dvc', *args], cwd=root,
                            env=env, capture_output=True, timeout=900)
    if result.returncode:
        raise RuntimeError(f'DVC {args[0]} failed (exit {result.returncode}); output withheld to protect credentials')
    return json.loads(result.stdout) if json_output else None


def verify(root, remote):
    root = root.resolve()
    env = os.environ.copy()
    env.update({'DVC_NO_ANALYTICS': 'true',
                'DVC_GLOBAL_CONFIG_DIR': str(root / '.dvc-user-config'),
                'DVC_SYSTEM_CONFIG_DIR': str(root / '.dvc-system-config'),
                'DVC_SITE_CACHE_DIR': str(root / '.dvc-site-cache')})
    summary = json.loads((root / 'reports/dataset_summary.json').read_bytes())
    original = check_fingerprints(root, summary['fingerprints'])
    require(run_dvc(root, env, 'status', '--json', json_output=True) == {},
            'Original pipeline is not up to date')
    require(run_dvc(root, env, 'status', '--cloud', '--remote', remote, '--json', json_output=True) == {},
            'Original local cache and remote are not synchronized')

    temporary_parent = root / '.dvc/tmp'
    temporary_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='phase11-restore-', dir=temporary_parent) as temporary:
        restored = Path(temporary)
        # Copy only metadata and code, never source data, outputs or existing cache.
        metadata = ['.dvc/config', '.dvc/config.local', 'data/raw.dvc', 'dvc.yaml',
                    'dvc.lock', 'source.json', 'src/rag_data/prepare.py',
                    'reports/dataset_summary.json', 'reports/source_exclusions.json']
        for relative in metadata:
            source = root / relative
            if source.exists():
                target = restored / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
        config = configparser.ConfigParser()
        config.read(restored / '.dvc/config')
        config.setdefault('core', {})
        config['core']['no_scm'] = 'true'
        config['cache'] = {'dir': 'cache', 'type': 'copy'}
        with (restored / '.dvc/config').open('w', encoding='utf-8') as handle:
            config.write(handle)
        isolated_env = env | {'DVC_SITE_CACHE_DIR': str(restored / '.site-cache')}
        require(not (restored / '.dvc/cache').exists(), 'Restore cache must start empty')
        require(not (restored / 'data/raw').exists() and not (restored / 'data/processed').exists(),
                'Restore workspace must start without datasets')
        run_dvc(restored, isolated_env, 'pull', '--remote', remote, '--jobs', '4')
        require((restored / '.dvc/cache').is_dir(), 'Independent cache was not populated')
        require(run_dvc(restored, isolated_env, 'status', '--json', json_output=True) == {},
                'Restored pipeline is not up to date')
        require(run_dvc(restored, isolated_env, 'status', '--cloud', '--remote', remote,
                        '--json', json_output=True) == {}, 'Restored cache is not synchronized')
        recovered = check_fingerprints(restored, summary['fingerprints'])
        require(original == recovered, 'Original and restored datasets differ')
    return {'remote': remote, 'remote_synchronized': True, 'empty_cache_restore': True,
            'restored_pipeline_up_to_date': True, 'temporary_restore_removed': True,
            'fingerprints_match': True, **recovered}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--remote', default='dagshub')
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.root, args.remote), indent=2))
    except Exception as error:
        # Tracebacks and remote response bodies may contain credentials; disclose only type.
        print(f'Restoration verification failed ({type(error).__name__}). No success report generated.', file=sys.stderr)
        sys.exit(1)
