"""Phase 4 CLI for Variant B and the development comparison with Variant A.

Evaluation opens only the 50 development questions.
"""
import argparse
from collections import Counter
import json
import os
import sys
import time

from classic_rag import ROOT, WARMUP, describe_llm, load_retriever, load_tokenizer, read, write
import numpy as np
from rag_data.agentic import AgenticRAG, AgentLLM
from rag_data.answer_eval import F1_THRESHOLD, score, summarize
from rag_data.classic import ClassicRAG, OllamaClient
from rag_data.retrieval import sha
from phase4_support import (SOURCES, digest, make_identity, resource_snapshot, resume_records,
                            trajectory_summary, utc_now)

VARIANTS = ('A', 'B')
RUNS = ROOT / 'artifacts/phase4'


def build():
    """Both variants share one retriever, model, tokenizer and context configuration."""
    config = read('configs/agentic_rag.json')
    shared = read(config['shared_config'])
    client = OllamaClient(shared['llm'])
    describe_llm(client, shared)  # Fail fast before the slower retriever load.
    count = load_tokenizer(shared)
    retriever, retrieval = load_retriever()
    top_k = retrieval['top_k']
    runners = {'A': ClassicRAG(retriever, client, read(shared['prompt_file']), shared, count, top_k),
               'B': AgenticRAG(retriever, AgentLLM(shared['llm']), read(config['prompt_file']), config, shared,
                               count, top_k)}
    return runners, client, config, shared, retrieval


def coverage(row, question):
    gold = {f['document_id'] for f in question['supporting_facts']}
    found = len(gold & set(row['retrieved_document_ids'])) / len(gold)
    visible = len(gold & {d['document_id'] for d in row['supplied_documents']}) / len(gold)
    return {'coverage_retrieved': found, 'coverage_final_context': visible,
            'all_support_retrieved': float(found == 1), 'all_support_final_context': float(visible == 1)}


def trajectory_metrics(rows):
    steps = [s for r in rows for s in r['trajectory']]
    tools = [s['tool'] for s in steps if s['tool']]
    proposed = sum(s['action'] == 'search' for s in steps)
    by_searches = {}
    for r in rows:
        by_searches.setdefault(r['retrieval_calls'], []).append(r['resolved'])
    return {'mean_agent_steps': float(np.mean([r['agent_steps'] for r in rows])),
            'successful_tool_call_rate': sum(t['status'] == 'ok' for t in tools) / len(tools) if tools else None,
            'repeated_query_rate': sum(r['repeated_queries'] for r in rows) / proposed if proposed else None,
            'invalid_action_rate': sum(r['invalid_actions'] for r in rows) / len(steps) if steps else None,
            'search_limit_hit_rate': float(np.mean([r['search_limit_reached'] for r in rows])),
            'llm_call_limit_hit_rate': float(np.mean([r['llm_limit_reached'] for r in rows])),
            'token_budget_violation_count': sum(bool(r.get('budget_violations')) for r in rows),
            'timeout_count': sum(r['status'] == 'timeout' for r in rows),
            'termination_reasons': dict(sorted(Counter(r['termination_reason'] for r in rows).items())),
            'resolution_by_search_calls': {str(k): {'n': len(v), 'resolved': sum(v), 'rate': sum(v) / len(v)}
                                           for k, v in sorted(by_searches.items())}}


def variant_metrics(rows):
    resolved = sum(r['resolved'] for r in rows)
    tokens = sum(r['total_tokens'] or 0 for r in rows)
    seconds = sum(r['end_to_end_latency_ms'] for r in rows) / 1000
    result = {**summarize(rows), **{k: float(np.mean([r[k] for r in rows])) for k in (
        'coverage_retrieved', 'coverage_final_context', 'all_support_retrieved', 'all_support_final_context')},
        'mean_retrieval_calls': float(np.mean([r['retrieval_calls'] for r in rows])),
        'mean_llm_calls': float(np.mean([r['llm_calls'] for r in rows])),
        'resolved': resolved, 'total_tokens': tokens, 'total_seconds': seconds,
        'tokens_per_resolved': tokens / resolved if resolved else None,
        'seconds_per_resolved': seconds / resolved if resolved else None}
    if 'trajectory' in rows[0]:
        result['trajectory'] = trajectory_metrics(rows)
    return result


def compare(a_rows, b_rows):
    """Paired development comparison, descriptive only: no significance test."""
    if len(a_rows) != len(b_rows) or any(a['question_id'] != b['question_id'] for a, b in zip(a_rows, b_rows)):
        raise ValueError('Comparison requires matching ordered question IDs')
    pairs = list(zip(a_rows, b_rows))
    outcomes = {name: [a['question_id'] for a, b in pairs if (a['resolved'], b['resolved']) == key]
                for name, key in {'both_succeed': (True, True), 'a_fails_b_succeeds': (False, True),
                                  'a_succeeds_b_fails': (True, False), 'both_fail': (False, False)}.items()}
    missing = [(a, b) for a, b in pairs if a['all_support_retrieved'] < 1]
    recovered = [(a, b) for a, b in missing if b['all_support_retrieved'] == 1]
    lost = [(a, b) for a, b in pairs if a['all_support_retrieved'] == 1 and b['all_support_retrieved'] < 1]
    extra = [b for b in b_rows if b['retrieval_calls'] > 1]

    def gained(b):
        """Did any search after the first one add a required document?"""
        seen = [{d['document_id'] for d in s['tool']['results']} for s in b['trajectory'] if s['tool']]
        return bool((set().union(*seen[1:]) - seen[0]) & set(b['gold_document_ids']))

    return {'outcomes': outcomes,
            'a_missing_evidence': len(missing), 'b_recovered_evidence': len(recovered),
            'b_recovered_and_resolved': sum(b['resolved'] for _, b in recovered),
            'b_lost_evidence_a_had': len(lost),
            'b_multi_search_questions': len(extra), 'b_extra_search_added_required_document': sum(map(gained, extra)),
            'b_extra_search_added_and_resolved': sum(gained(b) and b['resolved'] for b in extra)}


def by_slice(function, *groups):
    result = {}
    for name in ('all', 'bridge', 'comparison'):
        selected = [[r for r in rows if name == 'all' or r['type'] == name] for rows in groups]
        if selected[0]:
            result[name] = function(*selected)
    return result


def smoke(runners, client, config, shared, retrieval):
    """Persist real, hand-written smoke questions and a paired runtime estimate before evaluation."""
    identity = make_identity(describe_llm(client, shared), retrieval)
    results = []
    for question in (WARMUP, 'In which country was the director of the film Jurassic Park born?',
                     'Who is older, Christopher Nolan or Stanley Kubrick?'):
        for variant in VARIANTS:
            result = runners[variant].answer(question)
            results.append({'variant': variant, 'result': result})
            if result['status'] not in ('answered', 'refused'):
                raise RuntimeError(f"Smoke failed: {variant} {result['status']} {result['error']}")
    estimates = {v: float(np.mean([r['result']['end_to_end_latency_ms'] for r in results
                                  if r['variant'] == v])) * 50 / 1000 for v in VARIANTS}
    evidence = {'utc': utc_now(), 'identity': identity, 'run_key': digest(identity),
                'conditions': '3 hand-written questions per variant; includes cold-start effects; not a benchmark',
                'estimated_seconds': estimates, 'estimated_paired_seconds': sum(estimates.values()),
                'results': results, 'resources': resource_snapshot()}
    path = RUNS / f"smoke_{digest(identity)[:16]}.json"
    write(path, evidence)
    print(f"Smoke evidence: {path.name}; paired estimate {sum(estimates.values()):.0f} seconds", flush=True)
    return path


def evaluate(run):
    fingerprints = read('reports/dataset_summary.json')['fingerprints']
    if sha(ROOT / 'data/processed/development.json') != fingerprints['development.json']:
        raise ValueError('Development split fingerprint changed')
    questions = read('data/processed/development.json')
    if len(questions) != 50:
        raise ValueError('Evaluation requires exactly the existing 50 development questions')
    runners, client, config, shared, retrieval = build()
    before = resource_snapshot()
    smoke_path = smoke(runners, client, config, shared, retrieval)
    warmups = []
    for number in range(3):
        for variant in VARIANTS:
            r = runners[variant].answer(WARMUP)
            warmups.append({'variant': variant, 'warmup': number + 1, 'result': r})
            if r['status'] not in ('answered', 'refused'):
                raise RuntimeError(f"Warmup failed for {variant}: {r['status']} {r['error']}")
    llm = describe_llm(client, shared)
    identity = make_identity(llm, retrieval)
    key = digest(identity)
    # The file name binds results to one exact configuration, so different versions are never mixed.
    path = RUNS / f'run_{key[:16]}_{run}.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    done = resume_records(path, identity, questions)
    resumed = len(done)
    session_path = RUNS / f'session_{key[:16]}_{run}_{time.time_ns()}.json'
    session = {'run_key': key, 'run': run, 'identity': identity, 'start': before,
               'smoke_file': str(smoke_path.relative_to(ROOT)), 'warmups': warmups, 'resumed_results': resumed}
    write(session_path, session)
    with path.open('a', encoding='utf-8', newline='\n') as log:
        for number, q in enumerate(questions):
            # Alternate the order, so neither variant always benefits from a warmer machine.
            for variant in VARIANTS if number % 2 == 0 else reversed(VARIANTS):
                if (variant, q['question_id']) in done:
                    continue
                runner = runners[variant]
                # Only the question text reaches the model; the ID is a logging label.
                result = (runner.answer(q['question']) if variant == 'A'
                          else runner.answer(q['question'], q['question_id']))
                done[variant, q['question_id']] = result
                log.write(json.dumps({'run_key': key, 'identity': identity, 'utc': utc_now(),
                                      'variant': variant, 'question_id': q['question_id'],
                                      'result': result}, ensure_ascii=False) + '\n')
                log.flush()
                os.fsync(log.fileno())
            print(f'{number + 1}/{len(questions)}', flush=True)
    rows = {v: [{**score(done[v, q['question_id']], q), **coverage(done[v, q['question_id']], q),
                 'gold_document_ids': sorted({f['document_id'] for f in q['supporting_facts']})}
                for q in questions] for v in VARIANTS}
    if make_identity(describe_llm(client, shared), retrieval) != identity:
        raise ValueError('Model, artifact or evaluator configuration changed during evaluation')
    session['end'] = resource_snapshot()
    write(session_path, session)
    provenance = {'run_key': key, 'run': run, 'identity': identity, 'agent_config': config, 'shared_config': shared, 'llm': llm,
                  'retrieval': retrieval, 'resumed_results': resumed, 'session_file': str(session_path.relative_to(ROOT)),
                  'smoke_file': str(smoke_path.relative_to(ROOT)), 'resource_start': before, 'resource_end': session['end']}
    write(ROOT / 'reports/phase4_evaluation.json', {
        **provenance, 'resolution_rule': f'EM == 1 or F1 >= {F1_THRESHOLD}',
        'conditions': '3 warmups per variant on a non-dataset question; variants interleaved per question with '
                      'alternating order; one sequential pass; no reruns of failed requests',
        'metrics': {v: by_slice(variant_metrics, rows[v]) for v in VARIANTS},
        'comparison': by_slice(compare, rows['A'], rows['B']),
        'per_question': [{'question_id': a['question_id'], 'type': a['type'], 'question': a['question'],
                          'gold_answer': a['gold_answer'], **{v: {k: r[k] for k in (
                              'status', 'error', 'answer', 'em', 'f1', 'resolved', 'attribution', 'retrieval_calls',
                              'llm_calls', 'total_tokens', 'end_to_end_latency_ms', 'coverage_retrieved',
                              'coverage_final_context')} | ({k: r[k] for k in ('termination_reason',
                              'budget_violations', 'charged_tokens')} if v == 'B' else {})
                              for v, r in (('A', a), ('B', b))}}
                         for a, b in zip(rows['A'], rows['B'])]})
    predictions = {v: [{'question_id': q['question_id'], **{k: x for k, x in done[v, q['question_id']].items()
                                                            if k not in ('trajectory', 'question_id')}}
                       for q in questions] for v in VARIANTS}
    write(ROOT / 'reports/phase4_predictions.json', {'run_key': key, 'predictions': predictions})
    (ROOT / 'reports/phase4_trajectories.jsonl').write_text(
        ''.join(json.dumps({'run_key': key, **s}, ensure_ascii=False) + '\n'
                for q in questions for s in done['B', q['question_id']]['trajectory']),
        encoding='utf-8', newline='\n')
    (ROOT / 'reports/phase4_trajectory_summaries.jsonl').write_text(
        ''.join(json.dumps(trajectory_summary(done['B', q['question_id']], key), ensure_ascii=False) + '\n'
                for q in questions), encoding='utf-8', newline='\n')
    write(RUNS / f'evaluation_{key[:16]}_{run}.json', read('reports/phase4_evaluation.json'))
    print(json.dumps({v: {k: variant_metrics(rows[v])[k] for k in ('exact_match', 'f1', 'resolution_rate',
                     'mean_total_tokens', 'mean_retrieval_calls', 'mean_llm_calls')} for v in VARIANTS}, indent=2))


def show(steps):
    for s in steps:
        tool = s['tool'] or {}
        detail = f"query={s['query']!r} new={tool.get('new_documents')}" if s['action'] == 'search' else s.get('raw_output')
        print(f"step {s['step']} {s['action_status']} {s['action_error'] or ''} {detail} "
              f"tokens={s.get('cumulative_tokens')} llm_ms={s['llm_latency_ms']:.0f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['smoke', 'ask', 'evaluate', 'trajectory'])
    parser.add_argument('--question')
    parser.add_argument('--question-id')
    parser.add_argument('--run', type=int, default=1, help='repeat number; each repeat has its own resumable file')
    args = parser.parse_args()
    if args.command == 'trajectory':
        lines = (ROOT / 'reports/phase4_trajectories.jsonl').read_text(encoding='utf-8').splitlines()
        show([s for s in map(json.loads, lines) if s['question_id'] == args.question_id])
    elif args.command == 'evaluate':
        evaluate(args.run)
    elif args.command == 'smoke':
        smoke(*build())
    else:
        runner = build()[0]['B']
        # Smoke questions are hand-written, not taken from the dataset.
        questions = [args.question] if args.command == 'ask' else [
            WARMUP, 'In which country was the director of the film Jurassic Park born?',
            'Who is older, Christopher Nolan or Stanley Kubrick?']
        seconds = []
        for question in questions:
            start = time.perf_counter()
            r = runner.answer(question)
            seconds.append(time.perf_counter() - start)
            print(f"\n{question}\n{r['status']} ({r['termination_reason']}): {r['answer']!r} {r['citations']}")
            show(r['trajectory'])
        if args.command == 'smoke':
            print(f'\nEstimated Variant B runtime for 50 questions: {np.mean(seconds) * 50:.0f} s')


if __name__ == '__main__':
    sys.exit(main())
