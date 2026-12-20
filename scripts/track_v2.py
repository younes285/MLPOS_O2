"""Final-v2 MLflow tracking, separate from the original aborted experiment and pilot."""
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from mlflow.entities import Metric,Param
from mlflow_tracking import Tracker,numeric_metrics
from rag_data.serving import fingerprint
from final_experiment import save
from final_v2 import D,C
from serve import read


def main():
    summary=json.loads((D/'summary.json').read_bytes())
    validation=json.loads((D/'validation.json').read_bytes())
    assert validation['all_checks_passed']and summary['phase8_complete']
    tracker=Tracker(read('configs/offline_evaluation.json'))
    experiment='O2_RAG_Final_AB_v2'
    def history():
        prior={}
        for e in tracker.client.search_experiments():
            if e.name==experiment:
                continue
            for r in tracker.client.search_runs([e.experiment_id]):
                prior[r.info.run_id]=fingerprint(dict(params=r.data.params,metrics=r.data.metrics,tags=r.data.tags,status=r.info.status))
        return prior
    before=history()
    eid=tracker.experiment(experiment)
    frozen=summary['freeze']
    outputs=[]
    for variant in ('A','B','all'):
        params=dict(experiment_id=C['experiment_id'],variant=variant,planned_total=4000,completed_total=4000,
            manifest_hash=frozen['manifest_hash'],git_commit=frozen['git_commit'],
            pipeline_fingerprint=frozen['provenance']['pipeline_fingerprint'],model_digest=frozen['provenance']['model_digest'],
            dataset_fingerprint=frozen['provenance']['dataset_fingerprint'],cache_cap_MiB=512,
            prior_question_exposure=70,prior_results_excluded=True,untouched_holdout=False,
            resolution_rule='EM == 1 or F1 >= 0.8',simulated_satisfaction_only=True,
            final_outcome_significance_tests_executed=False)
        metrics=summary['metrics'][variant]
        key=frozen['manifest_hash']+'_'+variant
        payload=fingerprint(dict(params=params,metrics=metrics))
        found=tracker.client.search_runs([eid],filter_string=f"tags.o2_identity = '{key}'")
        assert len(found)<=1
        if found:
            run=found[0]
            assert run.data.tags['payload_sha256']==payload,'Immutable final run cannot be overwritten'
        else:
            run=tracker.client.create_run(eid,tags={'mlflow.runName':'final_v2_'+variant,'o2_identity':key,
                'payload_sha256':payload,'variant':variant,'split':'final_candidate_pool_v2',
                'execution_status':'complete','purpose':'descriptive_final_evaluation',
                'prior_question_exposure_disclosed':'70','historical':'false'})
        values=numeric_metrics(metrics)
        now=int(time.time()*1000)
        tracker.client.log_batch(run.info.run_id,metrics=[Metric(k,v,now,0)for k,v in values.items()],
            params=[Param(k,str(v))for k,v in params.items()])
        for name in ('manifest.json','freeze.json','summary.json','results.json','integrity.json','validation.json',
                     'complete.json','replay.json','runtime_summary.json','backend_cap_attestation.json','tests.xml'):
            path=D/name
            if path.exists():
                tracker.client.log_artifact(run.info.run_id,str(path),artifact_path='evidence')
        for name in ('configs/ab_experiment.yaml','configs/ab_experiment_v2.yaml','configs/recovery_v2.json','configs/backend_memory_v2.json'):
            tracker.client.log_artifact(run.info.run_id,str(ROOT/name),artifact_path='configuration')
        report=ROOT/'reports/phase8_ab_experiment.md'
        if report.exists():
            tracker.client.log_artifact(run.info.run_id,str(report),artifact_path='evidence')
        tracker.client.set_terminated(run.info.run_id,status='FINISHED')
        observed=tracker.client.get_run(run.info.run_id)
        assert observed.info.status=='FINISHED'and all(observed.data.metrics[k]==v for k,v in values.items())
        outputs.append(dict(variant=variant,run_id=run.info.run_id,metrics_verified=len(values),status='FINISHED'))
    assert history()==before
    result=dict(experiment=experiment,experiment_id=eid,runs=outputs,historical_runs_preserved=len(before),
        metric_readback_verified=True,original_aborted_runs_unchanged=True,completed_sample=4000)
    save(D/'mlflow.json',result)
    save(ROOT/'reports/phase8_v2_mlflow.json',result)
    snapshot=tracker.snapshot(D/'mlflow_snapshot')
    import hashlib
    files={p.relative_to(D).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()for p in (D/'mlflow_snapshot').rglob('*')if p.is_file()}
    save(D/'mlflow_snapshot_manifest.json',files)
    save(ROOT/'reports/phase8_v2_tracking_snapshot.json',dict(**snapshot,snapshot_files=len(files),historical_runs_preserved=len(before)))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
