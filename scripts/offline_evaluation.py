"""Phase 5: immutable paired pilot evaluation and separate MLflow development imports."""
import argparse
import json
import os
from pathlib import Path
import time

from agentic_rag import build, describe_llm
from classic_rag import ROOT, WARMUP, read, write
from phase4_support import digest, resource_snapshot, resume_records, trajectory_summary, utc_now
from pilot_support import analyze, git, historical_hashes, load_pilot, make_freeze
from mlflow_tracking import Tracker, parameters
from rag_data.retrieval import sha

BASE = ROOT / 'artifacts/phase5'


def frozen_run(built, config):
    runners, client, _, shared, retrieval = built
    freeze = make_freeze(describe_llm(client, shared), retrieval, config)
    key = digest(freeze)
    directory = BASE / 'runs' / key[:16]
    # A changed evaluator/config must not quietly start another pilot after exposure.
    for previous in (BASE / 'runs').glob('*/requests.jsonl'):
        if previous.parent != directory and previous.stat().st_size:
            raise ValueError('Pilot already started under another freeze; approval is required for a new study')
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'frozen_pipeline.json'
    if path.exists() and read(path.relative_to(ROOT)) != freeze:
        raise ValueError('Frozen pipeline identity mismatch')
    if not path.exists():
        write(path, freeze)
        write(directory / 'historical_hashes.json', historical_hashes())
        write(directory / 'freeze_record.json', {'utc': utc_now(), 'git_commit': git('rev-parse', 'HEAD'),
                                               'working_tree_dirty': bool(git('status', '--porcelain')),
                                               'run_key': key, 'pipeline_version': freeze['pipeline_version']})
    return freeze, key, directory


def smoke(built, freeze, key, directory):
    path = directory / 'smoke.json'
    if path.exists():
        evidence = json.loads(path.read_bytes())
        if evidence['run_key'] != key:
            raise ValueError('Incompatible smoke evidence')
        return evidence
    results = []
    for question in (WARMUP, 'In which country was the director of the film Jurassic Park born?',
                     'Who is older, Christopher Nolan or Stanley Kubrick?'):
        for variant in 'AB':
            result = built[0][variant].answer(question)
            results.append({'variant': variant, 'result': result})
            if result['status'] not in ('answered', 'refused'):
                write(path, {'run_key': key, 'utc': utc_now(), 'results': results, 'failed': True})
                raise RuntimeError(f"Smoke failed: {variant} {result['status']}")
    estimated = {v: sum(r['result']['end_to_end_latency_ms'] for r in results if r['variant'] == v) / 3 * 150 / 1000
                 for v in 'AB'}
    evidence = {'run_key': key, 'utc': utc_now(), 'hand_written_questions_only': True,
                'results': results, 'estimated_variant_seconds': estimated,
                'estimated_paired_seconds': sum(estimated.values()), 'resources': resource_snapshot()}
    write(path, evidence)
    return evidence


def export(directory, freeze, key, questions, done, sessions):
    rows, evaluation = analyze(questions, done)
    evaluation.update(run_key=key, split='pilot', n=150, frozen_pipeline='frozen_pipeline.json',
                      pipeline_version=freeze['pipeline_version'], sessions=sessions,
                      consistency_evaluation=freeze['protocol']['consistency_evaluation'])
    write(directory / 'evaluation.json', evaluation)
    for variant in 'AB':
        write(directory / f'predictions_{variant}.json', rows[variant])
    (directory / 'trajectory_summaries.jsonl').write_text(''.join(
        json.dumps(trajectory_summary(done['B', q['question_id']], key), ensure_ascii=False) + '\n'
        for q in questions), encoding='utf-8', newline='\n')
    write(directory / 'phase6_inputs.json', evaluation['phase6_inputs'])
    # Git receives compact measured summaries only, not pilot prompts/predictions/large tracking data.
    summary = {k: v for k, v in evaluation.items() if k not in ('phase6_inputs', 'comparison')}
    summary.update(comparison={s: {**{k: v for k, v in c.items() if k != 'outcomes'},
                                  'outcome_counts': {k: len(v) for k, v in c['outcomes'].items()}}
                               for s, c in evaluation['comparison'].items()},
                   artifact_directory=directory.relative_to(ROOT).as_posix())
    write(ROOT / 'reports/phase5_evaluation.json', summary)
    write(ROOT / 'reports/phase5_frozen_configurations.json', {'run_key': key, **freeze})
    return evaluation


def log_pilot(directory, freeze, key, config):
    evaluation = json.loads((directory / 'evaluation.json').read_bytes())
    tracker, runs = Tracker(config), []
    for variant in 'AB':
        artifacts = [directory / name for name in ('frozen_pipeline.json', 'evaluation.json',
                    f'predictions_{variant}.json', 'smoke.json', 'phase6_inputs.json')]
        if variant == 'B':
            artifacts.append(directory / 'trajectory_summaries.jsonl')
        if (ROOT / 'reports/phase5_offline_evaluation.md').exists():
            artifacts.append(ROOT / 'reports/phase5_offline_evaluation.md')
        runs.append(tracker.log(config['pilot_experiment'], key, variant, parameters(freeze, variant),
                                evaluation['metrics'][variant], artifacts))
    return tracker, runs


def evaluate():
    config = read('configs/offline_evaluation.json')
    questions = load_pilot(config)
    built = build()
    freeze, key, directory = frozen_run(built, config)
    path = directory / 'requests.jsonl'
    done = resume_records(path, freeze, questions)
    resumed = len(done)
    sessions = sorted(p.name for p in directory.glob('session_*.json'))
    if resumed < 300:
        evidence = smoke(built, freeze, key, directory)
        if evidence.get('failed'):
            raise RuntimeError('Saved smoke evidence failed; investigate before the pilot')
        print(f"Paired pilot runtime estimate: {evidence['estimated_paired_seconds']:.0f} seconds", flush=True)
        session = {'run_key': key, 'start': resource_snapshot(), 'resumed_results': resumed, 'warmups': []}
        session_path = directory / f'session_{time.time_ns()}.json'
        for number in range(config['warmups_per_variant']):
            for variant in 'AB':
                result = built[0][variant].answer(WARMUP)
                session['warmups'].append({'variant': variant, 'warmup': number + 1, 'result': result})
                if result['status'] not in ('answered', 'refused'):
                    write(session_path, session)
                    raise RuntimeError('Pilot warmup failed')
        write(session_path, session)
        with path.open('a', encoding='utf-8', newline='\n') as log:
            for number, question in enumerate(questions):
                for variant in ('AB' if number % 2 == 0 else 'BA'):
                    if (variant, question['question_id']) in done:
                        continue
                    # Gold answers, types and supporting facts stay outside both pipelines.
                    runner = built[0][variant]
                    result = (runner.answer(question['question']) if variant == 'A'
                              else runner.answer(question['question'], question['question_id']))
                    record = {'run_key': key, 'identity': freeze, 'variant': variant,
                              'question_id': question['question_id'], 'utc': utc_now(), 'result': result}
                    log.write(json.dumps(record, ensure_ascii=False) + '\n')
                    log.flush()
                    os.fsync(log.fileno())
                    done[variant, question['question_id']] = result
                print(f'{number + 1}/150', flush=True)
        if make_freeze(describe_llm(built[1], built[3]), built[4], config) != freeze:
            raise ValueError('Frozen pipelines/runtime changed during pilot; results must not be mixed')
        session['end'] = resource_snapshot()
        write(session_path, session)
        sessions.append(session_path.name)
    if historical_hashes() != read((directory / 'historical_hashes.json').relative_to(ROOT)):
        raise ValueError('Historical development artifacts changed')
    evaluation = export(directory, freeze, key, questions, done, sessions)
    tracker, runs = log_pilot(directory, freeze, key, config)
    write(ROOT / 'reports/phase5_mlflow.json', {'run_key': key, 'pilot_runs': runs,
          'tracking_database': config['tracking_database'], 'tracking_uri': tracker.uri})
    print(json.dumps({v: {k: evaluation['metrics'][v]['all'][k] for k in (
        'exact_match', 'f1', 'resolution_rate', 'mean_total_tokens', 'total_seconds')} for v in 'AB'}, indent=2))


def import_development():
    config = read('configs/offline_evaluation.json')
    tracker, imported = Tracker(config), []
    sources = [('phase3', 'reports/phase3_evaluation.json', ('A',), 'approved_classic'),
               ('phase4_historical1', 'artifacts/phase4/evaluation_run1.json', ('A', 'B'), 'before_corrections'),
               ('phase4_historical2', 'artifacts/phase4/history/evaluation_run2.json', ('A', 'B'), 'before_corrections'),
               ('phase4_corrected3', 'reports/phase4_evaluation.json', ('A', 'B'), 'corrected_phase4')]
    for label, source, variants, state in sources:
        e = read(source)
        for variant in variants:
            metrics = e['metrics'] if label == 'phase3' else e['metrics'][variant]
            shared = e.get('shared_config', e.get('config'))
            params = {'variant': variant, 'pipeline_state': state, 'source': source,
                      'source_sha256': sha(ROOT / source), 'dataset_fingerprint': e.get('dataset_sha256',
                           e.get('identity', {}).get('dataset_sha256')),
                      'development_fingerprint': e.get('development_sha256', e.get('identity', {}).get('development_sha256')),
                      'model_name': e['llm']['model'], 'model_digest': e['llm']['digest'],
                      'quantization': e['llm']['details']['quantization_level'], 'runtime_version': e['llm']['runtime_version'],
                      'retriever_mode': e['retrieval']['mode'], 'top_k': e['retrieval']['top_k'],
                      'seed': shared['llm']['seed'], 'resolution_rule': e['resolution_rule'],
                      'original_git_commit': 'not_recorded_in_original_metadata'}
            artifacts = [ROOT / source]
            if label == 'phase3':
                artifacts += [ROOT / 'reports/phase3_predictions.json', ROOT / 'reports/phase3_classic_rag.md']
            elif label == 'phase4_historical2':
                artifacts += [ROOT / 'artifacts/phase4/history/predictions_run2.json', ROOT / 'artifacts/phase4/history/trajectories_run2.jsonl']
            elif label == 'phase4_corrected3':
                artifacts += [ROOT / 'reports/phase4_predictions.json', ROOT / 'reports/phase4_trajectory_summaries.jsonl',
                              ROOT / 'reports/phase4_agentic_rag.md']
            else:
                artifacts += [ROOT / 'artifacts/phase4/run_1b6d1129870d1c15_1.jsonl']
            imported.append(tracker.log(config['development_experiment'], label, variant, params, metrics, artifacts, True))
    retrieval = read('reports/phase2_evaluation.json')
    imported.append(tracker.log(config['development_experiment'], 'phase2_retrieval', 'retrieval',
                    {'variant': 'retrieval', 'pipeline_state': 'historical_retrieval',
                     'dataset_fingerprint': retrieval['dataset_sha256'], 'source': 'reports/phase2_evaluation.json'},
                    {f"{r['mode']}_k{r['k']}_{r['slice']}": r for r in retrieval['aggregate']},
                    [ROOT / 'reports/phase2_evaluation.json', ROOT / 'reports/phase2_retrieval.md'], True))
    write(ROOT / 'reports/phase5_development_import.json', {'experiment': config['development_experiment'], 'runs': imported})
    print(f'Imported {len(imported)} historical runs into {config["development_experiment"]}; pilot results are separate.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('freeze', 'smoke', 'evaluate', 'import-development', 'log-results'))
    args = parser.parse_args()
    if args.command == 'import-development':
        import_development()
    elif args.command == 'evaluate':
        evaluate()
    elif args.command == 'log-results':
        summary = read('reports/phase5_evaluation.json')
        directory = ROOT / summary['artifact_directory']
        freeze = read((directory / 'frozen_pipeline.json').relative_to(ROOT))
        tracker, runs = log_pilot(directory, freeze, summary['run_key'], read('configs/offline_evaluation.json'))
        write(ROOT / 'reports/phase5_mlflow.json', {'run_key': summary['run_key'], 'pilot_runs': runs,
              'tracking_database': tracker.config['tracking_database'], 'tracking_uri': tracker.uri})
    else:
        config, built = read('configs/offline_evaluation.json'), build()
        freeze, key, directory = frozen_run(built, config)
        if args.command == 'smoke':
            evidence = smoke(built, freeze, key, directory)
            print(json.dumps({'run_key': key, 'estimated_paired_seconds': evidence['estimated_paired_seconds']}, indent=2))
        else:
            print(f'Frozen pipeline {freeze["pipeline_version"]}; identity {key}; {directory}')


if __name__ == '__main__':
    main()
