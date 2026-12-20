"""Render reports/phase4_agentic_rag.md from measured results only; refuses incomplete evidence."""
import json
import xml.etree.ElementTree as ET

from agentic_rag import ROOT, SOURCES, read
from rag_data.retrieval import sha
from report_classic import cell, clean

NOTES = ROOT / 'reports/phase4_notes.md'
SLICES = ('all', 'bridge', 'comparison')
METRICS = [('Exact Match', 'exact_match'), ('Mean F1', 'f1'), ('Resolution rate', 'resolution_rate'),
           ('Refusal rate', 'refusal_rate'), ('Invalid output rate', 'invalid_output_rate'), ('Error rate', 'error_rate'),
           ('Citation validity', 'citation_validity'), ('Supporting-document coverage, retrieved', 'coverage_retrieved'),
           ('Supporting-document coverage, final context', 'coverage_final_context'),
           ('All supporting documents retrieved', 'all_support_retrieved'),
           ('Latency mean (ms)', 'end_to_end_latency_ms.mean'), ('Latency median (ms)', 'end_to_end_latency_ms.median'),
           ('Latency p95 (ms)', 'end_to_end_latency_ms.p95'), ('Input tokens per question', 'mean_input_tokens'),
           ('Output tokens per question', 'mean_output_tokens'), ('Total tokens per question', 'mean_total_tokens'),
           ('Retrieval calls per question', 'mean_retrieval_calls'), ('LLM calls per question', 'mean_llm_calls')]


def get(metrics, path):
    for key in path.split('.'):
        metrics = metrics[key]
    return metrics


def main():
    e = read('reports/phase4_evaluation.json')
    validation = read('reports/phase4_validation.json')
    if validation['run_key'] != e['run_key'] or not validation['evaluation_metrics_recomputed']:
        raise ValueError('Run scripts/verify_phase4.py on the corrected evaluation first')
    rows, m, limits = e['per_question'], e['metrics'], e['agent_config']['limits']
    steps = [json.loads(x) for x in (ROOT / 'reports/phase4_trajectories.jsonl').read_text(encoding='utf-8').splitlines()]
    if len(rows) != 50 or {s['question_id'] for s in steps} != {r['question_id'] for r in rows}:
        raise ValueError('Expected results and trajectories for all 50 development questions')
    if any(sha(ROOT / name) != e['identity']['sources'][name] for name in SOURCES):
        raise ValueError('Code or configuration changed after the evaluation; run it again')
    if any(s['run_key'] != e['run_key'] for s in steps) or read('reports/phase4_predictions.json')['run_key'] != e['run_key']:
        raise ValueError('Result files come from different runs')
    counts = {k: 0 for k in ('tests', 'failures', 'errors', 'skipped')}
    for suite in ET.parse(ROOT / 'artifacts/phase4_tests.xml').getroot().iter('testsuite'):
        for key in counts:
            counts[key] += int(suite.get(key, 0))
    if counts['tests'] < 106 or counts['failures'] or counts['errors'] or counts['skipped']:
        raise ValueError(f'Full test run without failures or skips required: {counts}')
    prompt = read(e['agent_config']['prompt_file'])
    llm, compared = e['llm'], e['comparison']

    out = ['# Phase 4: Agentic RAG challenger (Variant B)', '', '## Architecture', '',
           'A plain Python loop, without an agent framework. At each step the model returns one JSON action,',
           '`search` or `final_answer`. The controller validates it, runs the search if allowed, adds the results to the',
           'evidence store of this request and asks again, until a final answer or a limit.', '',
           f"Both variants use {llm['model']} (digest `{llm['digest']}`, Ollama {llm['runtime_version']}), the same",
           f"{e['retrieval']['mode']} retriever with K={e['retrieval']['top_k']}, context limits, answer validator and scoring.", '',
           '## Search tool', '',
           '`search(query: str)` is read-only and searches the full corpus. It rejects empty, malformed and over-long',
           'queries, and returns ranked documents with IDs, titles, text and metadata.', '',
           '## Execution limits', '', '| Limit | Value |', '| --- | ---: |']
    out += [f"| {k.replace('_', ' ')} | {v} |" for k, v in limits.items()]
    out += ['', 'The last LLM call is reserved for the final answer. A repeated query is not executed and forces the final',
            'answer. Rejected actions use up an LLM call. A final answer needs at least one successful search.', '',
            'Remaining request time caps LLM and tool waits; the model transport and Qdrant receive timeouts too.',
            'Only the controller can commit evidence. Worker results that arrive after timeout are discarded, and',
            'late final answers are unresolved. A library or server may finish already-started computation later,',
            'but it has no access to the request evidence store or returned response. Scheduling overhead is not',
            'a real-time guarantee; this is a request deadline, not forced cancellation of remote GPU compute.', '',
            'Every call reserves prompt plus generation capacity. Actual model counts are checked before executing',
            'an action or accepting an answer; cumulative overruns terminate unresolved. Missing counts and failed',
            'calls are conservatively charged their full reserved capacity, with reported totals marked partial.', '',
            '## Evidence and safety', '',
            'Documents are deduplicated by corpus ID and distinct chunks are kept. Chunks enter the prompt by best rank,',
            'then search order; one that does not fit is skipped whole and recorded. Citations must point to evidence',
            'visible in the final call. Retrieved text is JSON-encoded, untrusted data. Only `search` is on the tool',
            'allowlist, and model output is never executed as code.', '',
            '## Prompt', '', f"Template `{prompt['version']}`.", '', '```text', prompt['system'], '', prompt['user'], '```', '',
            '## Development comparison', '', f"Resolution rule: `{e['resolution_rule']}`. {e['conditions']}.",
            f"Corrected run {e['run']}, identity `{e['run_key']}`; evaluator `{e['identity']['evaluator_version']}`.",
            'This is a development comparison, not the final A/B experiment. No significance test was run.', '',
            '| Metric | ' + ' | '.join(f'A {s} | B {s}' for s in SLICES) + ' | B − A, all |',
            '| --- |' + ' ---: |' * 7]
    for name, path in METRICS:
        values = [get(m[v][s], path) for s in SLICES for v in 'AB']
        difference = values[1] - values[0] if None not in values[:2] else None
        out.append(f'| {name} | ' + ' | '.join(map(cell, values)) + f' | {cell(difference)} |')
    out += ['', '## Resource use', '', '| Measure | A | B |', '| --- | ---: | ---: |']
    for name, key in [('Resolved questions', 'resolved'), ('Total tokens', 'total_tokens'),
                      ('Tokens per resolved question', 'tokens_per_resolved'), ('Total execution time (s)', 'total_seconds'),
                      ('Execution time per resolved question (s)', 'seconds_per_resolved')]:
        out.append(f"| {name} | {cell(m['A']['all'][key])} | {cell(m['B']['all'][key])} |")
    out += ['', 'These are measured values. The model runs locally, so no API price or energy cost is claimed.', '',
            '## Trajectory metrics (B)', '', '| Metric | all | bridge | comparison |', '| --- | ---: | ---: | ---: |']
    for key in ('mean_agent_steps', 'successful_tool_call_rate', 'repeated_query_rate', 'invalid_action_rate',
                'search_limit_hit_rate', 'llm_call_limit_hit_rate', 'token_budget_violation_count', 'timeout_count'):
        out.append(f"| {key.replace('_', ' ').capitalize()} | "
                   + ' | '.join(cell(m['B'][s]['trajectory'][key]) for s in SLICES) + ' |')
    trajectory = m['B']['all']['trajectory']
    out += ['', '| Searches | Questions | Resolved | Rate |', '| ---: | ---: | ---: | ---: |']
    out += [f"| {k} | {v['n']} | {v['resolved']} | {cell(v['rate'])} |"
            for k, v in trajectory['resolution_by_search_calls'].items()]
    out += ['', 'The agent chooses how often to search, so this table does not show the effect of searching more.', '',
            '| Termination reason | Questions |', '| --- | ---: |']
    out += [f"| {k.replace('_', ' ')} | {v} |" for k, v in trajectory['termination_reasons'].items()]
    smoke, session = read(e['smoke_file']), read(e['session_file'])
    out += ['', '## Smoke, runtime estimate and measurement conditions', '',
            'Six smoke results (three hand-written questions per variant) were saved before the development pass.',
            f"Estimated paired runtime: {smoke['estimated_paired_seconds']:.2f} s. Sum of measured request durations: "
            f"{m['A']['all']['total_seconds'] + m['B']['all']['total_seconds']:.2f} s (excludes smoke/warmups/setup).",
            f"Smoke record: `{e['smoke_file']}`. Session and six recorded warmups: `{e['session_file']}`.",
            f"Session UTC: {session['start']['utc']} to {session['end']['utc']}.",
            f"Available RAM at session start/end: {session['start']['ram_available_bytes'] / 2**30:.2f} / "
            f"{session['end']['ram_available_bytes'] / 2**30:.2f} GiB. Background applications were not controlled.",
            f"Resumed request results: {e['resumed_results']}. Failed requests are retained, never silently rerun.", '',
            'The compatibility identity binds dataset and actual artifact hashes, model digest/runtime, prompts,',
            'both configurations, retriever settings, scoring/evaluation code, dependency lock and hardware.',
            'Each incremental result carries this identity and is flushed to disk. Incompatible or duplicate records',
            'are rejected; only a torn final line can be recovered, with its original bytes saved separately.', '',
            'Standalone request records including normalized final output, termination, efficiency totals and all',
            'steps are in `reports/phase4_trajectory_summaries.jsonl`. Step-only logs remain available too.', '',
            '## Historical results before corrections', '',
            'These measurements used the controller with the defects described in the audit. They are preserved',
            'for comparison and are not evidence for the corrected implementation. The reason for the original',
            'second pass was not recorded; neither historical run is selected as a preferred measurement.', '',
            '| Run | A resolution | B resolution | B EM | B F1 | A mean / p95 ms | B mean / p95 ms | B tokens/question |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    history_runs = [read('artifacts/phase4/evaluation_run1.json'), read('artifacts/phase4/history/evaluation_run2.json'), e]
    for label, historical in zip(('Historical 1', 'Historical 2', 'Corrected 3'), history_runs):
        a, b = (historical['metrics'][v]['all'] for v in 'AB')
        out.append(f"| {label} | {cell(a['resolution_rate'])} | {cell(b['resolution_rate'])} | "
                   f"{cell(b['exact_match'])} | {cell(b['f1'])} | {cell(a['end_to_end_latency_ms']['mean'])} / "
                   f"{cell(a['end_to_end_latency_ms']['p95'])} | {cell(b['end_to_end_latency_ms']['mean'])} / "
                   f"{cell(b['end_to_end_latency_ms']['p95'])} | {cell(b['mean_total_tokens'])} |")
    out += ['', 'Historical raw runs, exported results and pre-correction source are preserved in the DVC-tracked',
            '`artifacts/phase4` directory; their original hashes are in `history/manifest.json`. Latency ordering',
            'reversed between the two historical runs, so hardware noise limits performance comparisons.', '']
    out += ['', '## Paired outcomes', '', '| Outcome | all | bridge | comparison |', '| --- | ---: | ---: | ---: |']
    for key in compared['all']['outcomes']:
        out.append(f"| {key.replace('_', ' ')} | " + ' | '.join(str(len(compared[s]['outcomes'][key])) for s in SLICES) + ' |')
    out += ['', '### Did the extra searches help?', '', '| Measure | Questions |', '| --- | ---: |']
    out += [f'| {name} | {compared["all"][key]} |' for name, key in [
        ('A missed at least one required document', 'a_missing_evidence'),
        ('... and B retrieved all of them', 'b_recovered_evidence'),
        ('... and B also resolved the question', 'b_recovered_and_resolved'),
        ('A had all required documents but B did not', 'b_lost_evidence_a_had'),
        ('B searched more than once', 'b_multi_search_questions'),
        ('... and a later search added a required document', 'b_extra_search_added_required_document'),
        ('... and B also resolved the question', 'b_extra_search_added_and_resolved')]]
    by_id = {r['question_id']: r for r in rows}
    out += ['', '## Representative trajectories', '']
    for key, identifiers in compared['all']['outcomes'].items():
        for identifier in identifiers[:2]:
            r = by_id[identifier]
            out += [f"**{key.replace('_', ' ').capitalize()}** (`{identifier}`): {clean(r['question'])}", '',
                    f"- Gold: {clean(r['gold_answer'])}. A: {clean(r['A']['answer'] or r['A']['status'])}. "
                    f"B: {clean(r['B']['answer'] or r['B']['status'])}."]
            for s in (s for s in steps if s['question_id'] == identifier):
                if s['action'] == 'search':
                    result = f"{s['tool']['new_documents']} new documents" if s['tool'] else f"rejected, {s['action_error']}"
                    out.append(f"- Step {s['step']}: search `{clean(s['query'])}` → {result}")
                else:
                    out.append(f"- Step {s['step']}: {s['action'] or 'invalid action'} → {s['action_error'] or s['action_status']}")
            out.append('')
    out += ['## Tests', '', f"{counts['tests']} tests, {counts['failures']} failures, {counts['errors']} errors, "
            f"{counts['skipped']} skipped, including real Ollama and Qdrant integration tests.", '']
    if not NOTES.exists():
        raise ValueError('Write the measured findings and limitations in reports/phase4_notes.md first')
    out += [NOTES.read_text(encoding='utf-8').strip(), '']
    (ROOT / 'reports/phase4_agentic_rag.md').write_text('\n'.join(out), encoding='utf-8', newline='\n')
    print('Wrote reports/phase4_agentic_rag.md')


if __name__ == '__main__':
    main()
