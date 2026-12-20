"""Separate final-candidate tracking, including honest KILLED status for protocol aborts."""
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from mlflow.entities import Metric, Param
from mlflow_tracking import Tracker, numeric_metrics
from rag_data.serving import fingerprint
from serve import read
from final_experiment import DIRECTORY, save


def main():
    summary = read('artifacts/phase8/summary.json')
    aborted = summary.get('status') == 'aborted'
    freeze = summary['freeze']
    metrics = summary['metrics_exposed_only'] if aborted else summary['metrics']
    tracker = Tracker(read('configs/offline_evaluation.json'))
    def old_state():
        state = {}
        for experiment in tracker.client.search_experiments():
            if experiment.name == 'O2_RAG_Final_AB':
                continue
            for run in tracker.client.search_runs([experiment.experiment_id]):
                state[run.info.run_id] = fingerprint(dict(params=run.data.params,metrics=run.data.metrics,
                    tags=run.data.tags,status=run.info.status))
        return state
    history = old_state()
    experiment_id = tracker.experiment('O2_RAG_Final_AB')
    logged = []
    for variant in ('A','B','all'):
        key = freeze['manifest_hash']+'_'+variant
        params = dict(variant=variant,git_commit=freeze['git_commit'],planned_sample_size=4000,
            completed_total=summary['integrity']['completed'] if aborted else 4000,
            manifest_hash=freeze['manifest_hash'],pipeline_fingerprint=freeze['provenance']['pipeline_fingerprint'],
            model_digest=freeze['provenance']['model_digest'],dataset_fingerprint=freeze['provenance']['dataset_fingerprint'],
            design_sha256=freeze['provenance']['design_sha256'],seed=42,assignment_version='sha256_u64_v1',
            resolution_rule='EM == 1 or F1 >= 0.8',simulated_satisfaction=True,
            experiment_valid_for_confirmatory_inference=not aborted,execution_status='aborted' if aborted else 'complete')
        payload = fingerprint(dict(params=params,metrics=metrics[variant]))
        existing = tracker.client.search_runs([experiment_id],filter_string=f"tags.o2_identity = '{key}'")
        assert len(existing) <= 1
        if existing:
            run = existing[0]
            assert run.data.tags['payload_sha256'] == payload, 'Existing final metrics cannot be overwritten'
        else:
            run = tracker.client.create_run(experiment_id,tags={'mlflow.runName':f'final_{variant}_'+('aborted' if aborted else 'complete'),
                'o2_identity':key,'payload_sha256':payload,'split':'final_candidate_pool',
                'execution_status':'aborted' if aborted else 'complete','valid_final_experiment':str(not aborted).lower(),
                'purpose':'descriptive_final_experiment','historical':'false','variant':variant})
        values = numeric_metrics(metrics[variant])
        now = int(time.time()*1000)
        tracker.client.log_batch(run.info.run_id,metrics=[Metric(k,v,now,0)for k,v in values.items()],
                                 params=[Param(k,str(v))for k,v in params.items()])
        for name in ('manifest.json','freeze.json','summary.json','results.json','integrity.json','validation.json',
                     'api_smoke.json','abort.json','tests.xml'):
            path = DIRECTORY/name
            if path.exists():
                tracker.client.log_artifact(run.info.run_id,str(path),artifact_path='evidence')
        tracker.client.log_artifact(run.info.run_id,str(ROOT/'configs/ab_experiment.yaml'),artifact_path='configuration')
        report = ROOT/'reports/phase8_ab_experiment.md'
        if report.exists():
            tracker.client.log_artifact(run.info.run_id,str(report),artifact_path='evidence')
        tracker.client.set_terminated(run.info.run_id,status='KILLED' if aborted else 'FINISHED')
        observed = tracker.client.get_run(run.info.run_id)
        assert all(observed.data.metrics[k] == v for k,v in values.items())
        assert observed.info.status == ('KILLED' if aborted else 'FINISHED')
        logged.append(dict(variant=variant,run_id=run.info.run_id,status=observed.info.status,metrics_verified=len(values)))
    assert old_state() == history
    record = dict(experiment='O2_RAG_Final_AB',experiment_id=experiment_id,runs=logged,
        historical_runs_preserved=len(history),metric_readback_verified=True,aborted=aborted,
        valid_for_final_confirmatory_inference=not aborted)
    save(ROOT/'reports/phase8_mlflow.json',record)
    save(DIRECTORY/'mlflow.json',record)
    snapshot = tracker.snapshot(DIRECTORY/'mlflow_snapshot')
    files = {p.relative_to(DIRECTORY).as_posix():__import__('hashlib').sha256(p.read_bytes()).hexdigest()
             for p in (DIRECTORY/'mlflow_snapshot').rglob('*')if p.is_file()}
    save(DIRECTORY/'mlflow_snapshot_manifest.json',files)
    save(ROOT/'reports/phase8_tracking_snapshot.json',dict(**snapshot,snapshot_files=len(files),
        historical_runs_preserved=len(history),new_runs=len(logged)))
    print(json.dumps(record,indent=2))


if __name__ == '__main__':
    main()
