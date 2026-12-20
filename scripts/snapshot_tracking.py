"""Finalize measured-token completeness metadata and back up local tracking without inference."""
import json
import sqlite3

from classic_rag import ROOT, read, write
from mlflow_tracking import Tracker
from rag_data.retrieval import sha


def main():
    config = read('configs/offline_evaluation.json')
    tracking, validation = read('reports/phase5_mlflow.json'), read('reports/phase5_validation.json')
    telemetry = read('reports/phase5_telemetry.json')
    if not (tracking['run_key'] == validation['run_key'] == telemetry['run_key']):
        raise ValueError('Tracking, validation and telemetry belong to different pilot runs')
    tracker = Tracker(config)
    for info in tracking['pilot_runs']:
        variant, run_id = info['variant'], info['run_id']
        measurement = telemetry['variants'][variant]
        tracker.client.set_tag(run_id, 'token_totals_are_lower_bounds', str(measurement['total_is_lower_bound']).lower())
        tracker.client.set_tag(run_id, 'fully_reported_token_requests', str(measurement['fully_reported_token_requests']))
        for key in ('fully_reported_token_requests', 'partial_or_missing_token_requests'):
            tracker.client.log_metric(run_id, 'all.' + key, measurement[key])
        for name in ('reports/phase5_telemetry.json', 'reports/phase5_validation.json', 'reports/phase5_offline_evaluation.md'):
            tracker.client.log_artifact(run_id, str(ROOT / name), artifact_path='evaluation')
    destination = ROOT / 'artifacts/phase5/tracking_snapshot'
    snapshot = tracker.snapshot(destination)
    with sqlite3.connect(destination / 'mlflow.db') as database:
        if database.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
            raise ValueError('MLflow backup integrity failed')
    manifest = {p.relative_to(destination).as_posix(): sha(p) for p in destination.rglob('*') if p.is_file()}
    write(ROOT / 'artifacts/phase5/tracking_snapshot_manifest.json', manifest)
    write(ROOT / 'reports/phase5_tracking_snapshot.json', {
        'run_key': tracking['run_key'], **snapshot, 'database_integrity': 'ok',
        'snapshot_files': len(manifest), 'database_sha256': manifest['mlflow.db'],
        'manifest': 'artifacts/phase5/tracking_snapshot_manifest.json',
        'pilot_runs': tracking['pilot_runs'], 'historical_runs': len(read('reports/phase5_development_import.json')['runs'])})
    print(f'Consistent MLflow backup: {len(manifest)} files; pilot token completeness and reports logged.')


if __name__ == '__main__':
    main()
