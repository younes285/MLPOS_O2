"""Track the proposed design separately from pilot/final experiments; no inference."""
import argparse
import hashlib
import json
import sqlite3
import time

from power_analysis import ROOT, read, sha, write
from mlflow_tracking import Tracker
from mlflow.entities import Metric, Param


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--snapshot', action='store_true')
    args = parser.parse_args()
    power = read('reports/phase6_power_analysis.json')
    artifacts = ('configs/ab_experiment.yaml', 'reports/phase6_power_analysis.json',
                 'reports/phase6_power_sensitivity.json', 'reports/phase6_statistical_analysis_plan.json',
                 'reports/phase6_experiment_design.md', 'reports/phase6_power_curve.png',
                 'reports/phase6_validation.json')
    identity_files = ('configs/ab_experiment.yaml', 'reports/phase6_power_analysis.json',
        'reports/phase6_power_sensitivity.json', 'reports/phase6_statistical_analysis_plan.json',
        'src/rag_data/experiment_design.py', 'scripts/power_analysis.py', 'scripts/power_sensitivity.py',
        'scripts/track_experiment_design.py', 'pyproject.toml', 'uv.lock')
    identity = {name: sha(name) for name in identity_files}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    tracker = Tracker(read('configs/offline_evaluation.json'))
    experiment_name = 'O2_RAG_Experiment_Design'
    experiment_id = tracker.experiment(experiment_name)
    matches = tracker.client.search_runs([experiment_id], filter_string=f"tags.o2_design_identity = '{key}'")
    if len(matches) > 1:
        raise ValueError('Duplicate design runs')
    params = {'experiment_id': power['experiment_id'], 'alpha': power['alpha'], 'power_target': power['target_power'],
              'design_status': power['status'], 'statsmodels': power['statsmodels_version'],
              'baseline_resolution': power['pilot']['baseline_rate'], 'pilot_B_resolution': power['pilot']['treatment_rate'],
              'proposed_practical_improvement_pp': power['practical_improvement_pp'],
              'recommended_total': power['recommended_total'], 'independent_capacity': power['capacity']['total'],
              'pipeline_version': power['provenance']['pipeline_version'], 'phase5_commit': power['provenance']['phase5_commit'],
              'pilot_run_key': power['provenance']['pilot_run_key'], 'config_sha256': power['provenance']['config_sha256'],
              'guardrails_approved': False, 'final_experiment_executed': False}
    metrics = {'capacity.mde80_pp': 100 * power['capacity']['mde_80'],
               'capacity.mde90_pp': 100 * power['capacity']['mde_90'],
               'capacity.power_pilot_effect': power['capacity']['observed_difference_power'],
               'capacity.power_5pp': power['capacity']['practical_5pp_power'],
               'runtime.estimated_hours': power['runtime']['pilot_mean_projection_hours'],
               'runtime.tokens_lower_bound': power['runtime']['observed_token_projection_lower_bound']}
    for row in power['scenarios']:
        metrics.update({f"{row['scenario']}.total_required": row['total_participants'],
                        f"{row['scenario']}.power_at_capacity": row['power_at_capacity']})
    if matches:
        run = matches[0]
    else:
        run = tracker.client.create_run(experiment_id, tags={'mlflow.runName': 'o2_rag_ab_v1_proposed',
             'o2_design_identity': key, 'split': 'design', 'purpose': 'planning_only_no_final_inference',
             'design_status': power['status'], 'guardrails_approved': 'false', 'final_experiment_executed': 'false'})
    run_id = run.info.run_id
    if not matches or run.info.status != 'FINISHED':
        tracker.client.log_batch(run_id, metrics=[Metric(k, float(v), int(time.time()*1000), 0) for k,v in metrics.items()],
                                  params=[Param(k, str(v)) for k,v in params.items()])
    observed = tracker.client.get_run(run_id)
    assert all(observed.data.metrics[k] == v for k,v in metrics.items())
    assert all(observed.data.params[k] == str(v) for k,v in params.items())
    for name in artifacts:
        tracker.client.log_artifact(run_id, str(ROOT / name), artifact_path='design')
    tracker.client.set_terminated(run_id, status='FINISHED')
    info = {'experiment_name': experiment_name, 'experiment_id': experiment_id, 'run_id': run_id,
            'design_identity': key, 'source_hashes': identity, 'status': power['status'],
            'ui_path': f'/#/experiments/{experiment_id}/runs/{run_id}', 'final_experiment_executed': False,
            'metrics_readback_verified': len(metrics)}
    write('reports/phase6_mlflow.json', info)
    if args.snapshot:
        destination = ROOT / 'artifacts/phase6/tracking_snapshot'
        snapshot = tracker.snapshot(destination)
        with sqlite3.connect(destination / 'mlflow.db') as db:
            assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
            count = db.execute('SELECT COUNT(*) FROM runs').fetchone()[0]
        manifest = {p.relative_to(destination).as_posix(): sha(p.relative_to(ROOT)) for p in destination.rglob('*') if p.is_file()}
        write('artifacts/phase6/tracking_snapshot_manifest.json', manifest)
        write('reports/phase6_tracking_snapshot.json', {**snapshot, 'database_integrity': 'ok',
              'database_sha256': manifest['mlflow.db'], 'snapshot_files': len(manifest), 'stored_runs': count,
              'manifest': 'artifacts/phase6/tracking_snapshot_manifest.json', 'design_run_id': run_id})
    print(f'Design-only MLflow run {run_id}, experiment {experiment_name}; proposed/not approved. No final experiment executed.')


if __name__ == '__main__':
    main()
