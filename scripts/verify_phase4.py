"""Recompute corrected Phase 4 results and verify preserved historical files without inference."""
import json
import xml.etree.ElementTree as ET

from agentic_rag import ROOT, by_slice, compare, coverage, read, variant_metrics
from audit_phase4 import same
from phase4_support import digest, make_identity, resume_records, verify_artifacts
from rag_data.answer_eval import score
from rag_data.retrieval import sha


def main():
    e = read('reports/phase4_evaluation.json')
    same(e['identity'], make_identity(e['llm'], e['retrieval']))
    assert digest(e['identity']) == e['run_key']
    history = read('artifacts/phase4/history/manifest.json')
    for name, expected in history.items():
        assert sha(ROOT / name) == expected, name
    questions = read('data/processed/development.json')
    assert len(questions) == 50
    path = ROOT / f"artifacts/phase4/run_{e['run_key'][:16]}_{e['run']}.jsonl"
    done = resume_records(path, e['identity'], questions)
    assert len(done) == 100
    logs = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    assert [(r['variant'], r['question_id']) for r in logs] == [
        (v, q['question_id']) for i, q in enumerate(questions) for v in ('AB' if i % 2 == 0 else 'BA')]
    rows = {v: [{**score(done[v, q['question_id']], q), **coverage(done[v, q['question_id']], q),
                 'gold_document_ids': sorted({f['document_id'] for f in q['supporting_facts']})}
                for q in questions] for v in 'AB'}
    same({v: by_slice(variant_metrics, rows[v]) for v in 'AB'}, e['metrics'])
    same(by_slice(compare, rows['A'], rows['B']), e['comparison'])
    predictions = read('reports/phase4_predictions.json')
    assert predictions['run_key'] == e['run_key']
    for v in 'AB':
        expected = [{'question_id': q['question_id'], **{k: value for k, value in done[v, q['question_id']].items()
                                                      if k not in ('trajectory', 'question_id')}} for q in questions]
        same(predictions['predictions'][v], expected)
    steps = [json.loads(line) for line in (ROOT / 'reports/phase4_trajectories.jsonl').read_text(encoding='utf-8').splitlines()]
    same(steps, [{'run_key': e['run_key'], **s} for q in questions for s in done['B', q['question_id']]['trajectory']])
    summaries = [json.loads(line) for line in (ROOT / 'reports/phase4_trajectory_summaries.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(summaries) == 50
    for q, summary in zip(questions, summaries):
        r = done['B', q['question_id']]
        assert summary['run_key'] == e['run_key'] and summary['question_id'] == q['question_id']
        same({k: summary[k] for k in r if k != 'raw_output'}, {k: v for k, v in r.items() if k != 'raw_output'})
        if r['status'] == 'answered':
            assert not r['budget_violations']
            assert r['charged_tokens'] <= e['agent_config']['limits']['cumulative_token_budget']
            assert r['end_to_end_latency_ms'] < 1000 * e['agent_config']['limits']['total_timeout_seconds']
        assert set(r['cited_document_ids']) <= {d['document_id'] for d in r['supplied_documents']}
        assert r['llm_calls'] == len(r['trajectory']) <= e['agent_config']['limits']['max_llm_calls']
        assert r['retrieval_calls'] == sum(s['tool'] is not None for s in r['trajectory'])
        if r['token_source'] == 'ollama':
            for k in ('input_tokens', 'output_tokens'):
                assert r[k] == sum(s[k] for s in r['trajectory'])
            assert r['total_tokens'] == r['input_tokens'] + r['output_tokens'] == r['charged_tokens']
    smoke = read(e['smoke_file'])
    session = read(e['session_file'])
    same(smoke['identity'], e['identity'])
    same(session['identity'], e['identity'])
    assert len(smoke['results']) == 6 and smoke['estimated_paired_seconds'] > 0
    assert len(session['warmups']) == 6 and session['start']['utc'] < session['end']['utc']
    counts = {k: 0 for k in ('tests', 'failures', 'errors', 'skipped')}
    for suite in ET.parse(ROOT / 'artifacts/phase4_tests.xml').getroot().iter('testsuite'):
        for k in counts:
            counts[k] += int(suite.get(k, 0))
    assert counts['tests'] >= 109 and not any(counts[k] for k in ('failures', 'errors', 'skipped')), counts
    _, fingerprints = verify_artifacts()
    result = {'run_key': e['run_key'], 'evaluation_metrics_recomputed': True, 'predictions_match_raw_log': True,
              'standalone_trajectories_verified': 50, 'paired_results': len(done),
              'historical_files_preserved': history, 'artifact_sha256': fingerprints, 'tests': counts,
              'smoke_and_warmups_verified': True,
              'budget_violations': e['metrics']['B']['all']['trajectory']['token_budget_violation_count'],
              'timeouts': e['metrics']['B']['all']['trajectory']['timeout_count']}
    (ROOT / 'reports/phase4_validation.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print('Verified corrected paired results, metrics, standalone trajectories, provenance, smoke, tests and historical hashes.')


if __name__ == '__main__':
    main()
