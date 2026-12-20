"""Independently recompute pilot results and verify freeze, history and MLflow readback."""
import json
import xml.etree.ElementTree as ET

from audit_phase4 import same
from classic_rag import ROOT, read, write
from mlflow_tracking import Tracker, numeric_metrics, parameters
from phase4_support import digest, resume_records
from pilot_support import analyze, historical_hashes, load_pilot, verify_inputs
from rag_data.retrieval import sha


def main():
    compact = read('reports/phase5_evaluation.json')
    directory = ROOT / compact['artifact_directory']
    freeze = json.loads((directory / 'frozen_pipeline.json').read_bytes())
    key = digest(freeze)
    assert key == compact['run_key'] and freeze['split'] == 'pilot'
    same(verify_inputs(), freeze['inputs'])
    for group in ('pipeline_sources', 'evaluator_sources'):
        for name, expected in freeze[group].items():
            assert sha(ROOT / name) == expected, name
    same(historical_hashes(), json.loads((directory / 'historical_hashes.json').read_bytes()))
    questions = load_pilot(freeze['protocol'])
    done = resume_records(directory / 'requests.jsonl', freeze, questions)
    assert len(done) == 300
    records = [json.loads(line) for line in (directory / 'requests.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [(r['variant'], r['question_id']) for r in records] == [
        (v, q['question_id']) for i, q in enumerate(questions) for v in ('AB' if i % 2 == 0 else 'BA')]
    rows, recomputed = analyze(questions, done)
    saved = json.loads((directory / 'evaluation.json').read_bytes())
    for name, expected in recomputed.items():
        same(saved[name], expected)
    for v in 'AB':
        same(json.loads((directory / f'predictions_{v}.json').read_bytes()), rows[v])
    telemetry = {}
    for v in 'AB':
        complete = sum(r['token_source'] == 'ollama' and r['total_tokens'] is not None for r in rows[v])
        telemetry[v] = {'requests': len(rows[v]), 'fully_reported_token_requests': complete,
                        'partial_or_missing_token_requests': len(rows[v]) - complete,
                        'observed_total_tokens': sum(r['total_tokens'] or 0 for r in rows[v]),
                        'total_is_lower_bound': complete != len(rows[v]),
                        'budget_charged_tokens': sum(r.get('charged_tokens', 0) for r in rows[v]) if v == 'B' else None}
    write(ROOT / 'reports/phase5_telemetry.json', {'run_key': key, 'variants': telemetry,
          'note': 'A failed backend call may not report token use. Observed totals and derived resource ratios are lower bounds when telemetry is partial; conservative agent budget charges are not measured consumption.'})
    summaries = [json.loads(line) for line in (directory / 'trajectory_summaries.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(summaries) == 150
    for q, summary in zip(questions, summaries):
        r = done['B', q['question_id']]
        same({k: summary[k] for k in r if k != 'raw_output'}, {k: v for k, v in r.items() if k != 'raw_output'})
        assert r['llm_calls'] == len(r['trajectory']) <= freeze['agent_config']['limits']['max_llm_calls']
        assert r['retrieval_calls'] == sum(s['tool'] is not None for s in r['trajectory']) <= freeze['agent_config']['limits']['max_search_calls']
        if r['status'] == 'answered':
            assert r['charged_tokens'] <= freeze['agent_config']['limits']['cumulative_token_budget']
            assert not r['budget_violations']
            assert r['end_to_end_latency_ms'] < 1000 * freeze['agent_config']['limits']['total_timeout_seconds']
        if r['token_source'] == 'ollama':
            assert r['total_tokens'] == sum(s['input_tokens'] + s['output_tokens'] for s in r['trajectory'])
        assert set(r['cited_document_ids']) <= {d['document_id'] for d in r['supplied_documents']}
        if done['A', q['question_id']]['status'] in ('answered', 'refused'):
            assert (done['A', q['question_id']]['retrieval_calls'], done['A', q['question_id']]['llm_calls']) == (1, 1)
    smoke = json.loads((directory / 'smoke.json').read_bytes())
    assert smoke['run_key'] == key and smoke['estimated_paired_seconds'] > 0 and len(smoke['results']) == 6
    for name in saved['sessions']:
        session = json.loads((directory / name).read_bytes())
        assert session['run_key'] == key and len(session['warmups']) == 6
    tracker = Tracker(freeze['protocol'])
    tracking = read('reports/phase5_mlflow.json')
    for run_info in tracking['pilot_runs']:
        variant = run_info['variant']
        run = tracker.client.get_run(run_info['run_id'])
        assert run.info.status == 'FINISHED' and run.data.tags['split'] == 'pilot'
        for k, v in numeric_metrics(saved['metrics'][variant]).items():
            assert run.data.metrics[k] == v, (variant, k)
        for k, v in parameters(freeze, variant).items():
            assert run.data.params[k] == str(v)
        artifacts = {x.path for x in tracker.client.list_artifacts(run.info.run_id, 'evaluation')}
        assert f'evaluation/predictions_{variant}.json' in artifacts
    imports = read('reports/phase5_development_import.json')
    assert len(imports['runs']) == 8
    for info in imports['runs']:
        run = tracker.client.get_run(info['run_id'])
        assert run.data.tags['split'] == 'development' and run.data.tags['historical'] == 'true'
        assert info['experiment_id'] != tracking['pilot_runs'][0]['experiment_id']
    counts = {k: 0 for k in ('tests', 'failures', 'errors', 'skipped')}
    for suite in ET.parse(ROOT / 'artifacts/phase5_tests.xml').getroot().iter('testsuite'):
        for k in counts:
            counts[k] += int(suite.get(k, 0))
    assert counts['tests'] >= 139 and not any(counts[k] for k in ('failures', 'errors', 'skipped')), counts
    write(ROOT / 'reports/phase5_validation.json', {
        'run_key': key, 'paired_requests': 300, 'pilot_questions': 150, 'pilot_types': {'bridge': 120, 'comparison': 30},
        'candidate_questions_loaded': False, 'frozen_pipeline_sources_match': True,
        'historical_artifacts_unchanged': True, 'all_metrics_recomputed': True,
        'standalone_agent_trajectories_verified': 150, 'mlflow_pilot_runs_verified': 2,
        'historical_mlflow_runs_verified': 8, 'smoke_estimate_verified': True,
        'fingerprint_evidence': freeze['inputs'], 'token_telemetry': telemetry, 'tests': counts})
    print('Verified 300 paired requests, all pilot metrics, trajectories, freeze, historical hashes and MLflow readback.')


if __name__ == '__main__':
    main()
