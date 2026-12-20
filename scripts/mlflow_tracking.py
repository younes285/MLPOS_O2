"""Persistent local MLflow tracking, explicit historical separation and portable backup."""
import json
import math
from pathlib import Path
import shutil
import sqlite3

from mlflow import MlflowClient
from mlflow.entities import Metric, Param

from classic_rag import ROOT, read
from phase4_support import digest


def numeric_metrics(value, prefix=''):
    result = {}
    for key, item in value.items():
        name = prefix + str(key)
        if isinstance(item, dict):
            result.update(numeric_metrics(item, name + '.'))
        elif isinstance(item, (int, float)) and math.isfinite(item):
            result[name] = float(item)
    return result


def parameters(freeze, variant):
    shared, agent = freeze['classic_config'], freeze['agent_config']
    model, selected = freeze['model'], freeze['retrieval']
    prompt = shared['prompt_file'] if variant == 'A' else agent['prompt_file']
    return {'variant': variant, 'dataset_fingerprint': freeze['inputs']['dataset_sha256'],
            'pilot_fingerprint': freeze['inputs']['checked_sha256']['pilot.json'],
            'model_name': model['model'], 'model_digest': model['digest'],
            'quantization': model['details']['quantization_level'], 'runtime': model['runtime'],
            'runtime_version': model['runtime_version'], 'retriever_mode': selected['mode'], 'top_k': selected['top_k'],
            'embedding_revision': read('configs/retrieval.json')['revision'],
            'prompt_version': read(prompt)['version'], 'prompt_sha256': freeze['pipeline_sources'][prompt],
            'git_commit': freeze['approved_pipeline_commit'], 'pipeline_version': freeze['pipeline_version'],
            'context_budget': shared['context']['evidence_token_budget'], 'context_window': shared['llm']['context_window'],
            'max_output_tokens': shared['llm']['max_output_tokens'], 'seed': shared['llm']['seed'],
            'hardware': json.dumps(selected['encoder_hardware'], sort_keys=True),
            'runtime_configuration': json.dumps(shared['llm'], sort_keys=True),
            'agent_limits': json.dumps(agent['limits'], sort_keys=True) if variant == 'B' else 'not_applicable',
            'resolution_rule': freeze['resolution_rule'], 'evaluator_version': freeze['evaluator_version']}


class Tracker:
    def __init__(self, config, root=ROOT):
        self.root, self.config = root, config
        self.database = root / config['tracking_database']
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self.uri = 'sqlite:///' + self.database.resolve().as_posix()
        self.client = MlflowClient(tracking_uri=self.uri)

    def experiment(self, name):
        existing = self.client.get_experiment_by_name(name)
        if existing:
            return existing.experiment_id
        artifacts = (self.root / self.config['tracking_artifacts'] / name).resolve()
        artifacts.mkdir(parents=True, exist_ok=True)
        return self.client.create_experiment(name, artifact_location=artifacts.as_uri())

    def log(self, experiment, key, variant, params, metrics, artifacts, historical=False):
        experiment_id = self.experiment(experiment)
        identity = f'{key}_{variant}'
        payload = digest({'params': params, 'metrics': metrics})
        runs = self.client.search_runs([experiment_id], filter_string=f"tags.o2_identity = '{identity}'")
        if len(runs) > 1:
            raise ValueError('Duplicate MLflow run identity')
        if runs:
            run = runs[0]
            if run.data.tags.get('payload_sha256') != payload:
                raise ValueError('Existing MLflow run has incompatible metrics or parameters')
        else:
            run = self.client.create_run(experiment_id, tags={
                'mlflow.runName': f'{key}_{variant}', 'o2_identity': identity, 'payload_sha256': payload,
                'variant': variant, 'split': 'development' if historical else 'pilot',
                'historical': str(historical).lower(), 'pipeline_state': params.get('pipeline_state', 'frozen_phase4'),
                'purpose': 'offline_evaluation_only'})
        run_id = run.info.run_id
        values = numeric_metrics(metrics)
        import time
        timestamp = int(time.time() * 1000)
        self.client.log_batch(run_id, metrics=[Metric(k, v, timestamp, 0) for k, v in values.items()],
                              params=[Param(k, str(v)) for k, v in params.items()])
        # Re-logging the same immutable artifacts is safe and repairs an interrupted logging step.
        for path in artifacts:
            self.client.log_artifact(run_id, str(path), artifact_path='evaluation')
        self.client.set_terminated(run_id, status='FINISHED')
        observed = self.client.get_run(run_id)
        for key, value in values.items():
            if observed.data.metrics.get(key) != value:
                raise ValueError('MLflow metric readback mismatch')
        return {'experiment_name': experiment, 'experiment_id': experiment_id, 'run_id': run_id,
                'variant': variant, 'split': 'development' if historical else 'pilot',
                'ui_path': f'/#/experiments/{experiment_id}/runs/{run_id}', 'metrics_verified': len(values)}

    def snapshot(self, destination):
        destination.mkdir(parents=True, exist_ok=True)
        # sqlite backup produces a consistent standalone database even with WAL enabled.
        with sqlite3.connect(str(self.database)) as source, sqlite3.connect(str(destination / 'mlflow.db')) as target:
            source.backup(target)
        artifacts = self.root / self.config['tracking_artifacts']
        if artifacts.exists():
            shutil.copytree(artifacts, destination / 'artifacts', dirs_exist_ok=True)
        return {'database': str(self.database.relative_to(self.root)),
                'artifact_store': self.config['tracking_artifacts'], 'snapshot': str(destination.relative_to(self.root)),
                'tracking_uri': self.uri,
                'relocation_note': 'Artifact URIs in the SQLite snapshot reference this original workspace. On another path, re-log the versioned results with the CLI into a fresh local store.'}
