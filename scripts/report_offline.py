"""Render Phase 5 only from verified pilot measurements and local MLflow run records."""
import json

from classic_rag import ROOT, read
from report_classic import cell, clean


def get(value, path):
    for name in path.split('.'):
        value = value[name]
    return value


def main():
    compact, validation = read('reports/phase5_evaluation.json'), read('reports/phase5_validation.json')
    if compact['run_key'] != validation['run_key'] or not validation['all_metrics_recomputed']:
        raise ValueError('Verify the pilot evaluation before generating the report')
    directory = ROOT / compact['artifact_directory']
    e = json.loads((directory / 'evaluation.json').read_bytes())
    freeze = json.loads((directory / 'frozen_pipeline.json').read_bytes())
    smoke = json.loads((directory / 'smoke.json').read_bytes())
    freeze_record = json.loads((directory / 'freeze_record.json').read_bytes())
    m = e['metrics']
    tracking, development = read('reports/phase5_mlflow.json'), read('reports/phase5_development_import.json')
    telemetry = read('reports/phase5_telemetry.json')['variants']
    out = ['# Phase 5: Offline pilot evaluation and MLflow tracking', '',
           '## Frozen pipelines and protocol', '',
           f"Freeze `{compact['run_key']}`; pipeline version `{freeze['pipeline_version']}`.",
           f"Approved pipeline Git commit: `{freeze['approved_pipeline_commit']}`. The evaluator working tree was",
           f"recorded dirty={freeze_record['working_tree_dirty']} before its publication; exact evaluator sources and",
           'dependency-lock hashes are included in the immutable freeze, rather than pretending they were in the base commit.', '',
           'Classic RAG and Agentic RAG reuse the approved Phase 4 sources without architecture, prompt, retrieval,',
           'normalization or threshold changes. No training, model registration or pilot-driven tuning was performed.', '',
           '| Setting | Frozen value |', '| --- | --- |',
           f"| Dataset fingerprint | `{freeze['inputs']['dataset_sha256']}` |",
           f"| Pilot SHA-256 | `{freeze['inputs']['checked_sha256']['pilot.json']}` |",
           f"| Model / quantization | {freeze['model']['model']} / {freeze['model']['details']['quantization_level']} |",
           f"| Model digest | `{freeze['model']['digest']}` |",
           f"| Runtime | {freeze['model']['runtime']} {freeze['model']['runtime_version']} |",
           f"| Retriever | {freeze['retrieval']['mode']}, K={freeze['retrieval']['top_k']} |",
           f"| Embedding revision | `{read('configs/retrieval.json')['revision']}` |",
           f"| Context / evidence / output budget | {freeze['classic_config']['llm']['context_window']} / "
           f"{freeze['classic_config']['context']['evidence_token_budget']} / {freeze['classic_config']['llm']['max_output_tokens']} tokens |",
           f"| Agent limits | `{json.dumps(freeze['agent_config']['limits'], sort_keys=True)}` |",
           f"| Seed / temperature | {freeze['classic_config']['llm']['seed']} / {freeze['classic_config']['llm']['temperature']} |", '',
           'Prompt versions, both prompt hashes, complete configurations, model details, hardware and runtime',
           'are in `reports/phase5_frozen_configurations.json` and the DVC freeze file.', '',
           'Exactly 150 existing pilot questions (120 bridge, 30 comparison) were evaluated with both variants.',
           'Questions retain the original split order; pairs run sequentially AB, BA, AB, BA. Both variants receive',
           'three warmups on the same hand-written question. Gold answers/types/support annotations reach only',
           'the offline scorer, never either inference pipeline. The 4,000 candidate questions were not loaded.',
           'Integrity checks preserve their recorded fingerprint through existing DVC metadata; the new pilot',
           'evaluator does not open that file. Existing full-suite integrity tests only hash dataset bytes.', '',
           'Resolution remains `EM == 1 or F1 >= 0.8`. Every failure, refusal and invalid output stays unresolved',
           'in the denominator. Incremental results include full freeze provenance, fsync after each response and',
           'strict resume validation; completed valid or failed responses are never rerun merely for their outcome.', '',
           '## Actual pilot results', '', '| Metric | A all | B all | A bridge | B bridge | A comparison | B comparison |',
           '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    fields = [('N', 'n'), ('Exact Match', 'exact_match'), ('Mean F1', 'f1'), ('Resolution rate', 'resolution_rate'),
              ('Refusal rate', 'refusal_rate'), ('Invalid output rate', 'invalid_output_rate'), ('Error rate', 'error_rate'),
              ('Citation validity', 'citation_validity'), ('Supporting-document coverage', 'coverage_retrieved'),
              ('All supporting documents hit', 'all_support_retrieved'), ('Final-context supporting coverage', 'coverage_final_context'),
              ('Latency mean ms', 'end_to_end_latency_ms.mean'), ('Latency median ms', 'end_to_end_latency_ms.median'),
              ('Latency p95 ms', 'end_to_end_latency_ms.p95'), ('Mean input tokens', 'mean_input_tokens'),
              ('Mean output tokens', 'mean_output_tokens'), ('Mean total tokens', 'mean_total_tokens'),
              ('Mean retrieval calls', 'mean_retrieval_calls'), ('Mean LLM calls', 'mean_llm_calls')]
    for label, path in fields:
        out.append(f'| {label} | ' + ' | '.join(cell(get(m[v][s], path)) for s in ('all', 'bridge', 'comparison') for v in 'AB') + ' |')
    out += ['', 'Citation validity checks IDs against visible evidence, not semantic entailment or factual grounding.', '',
            '## Resource efficiency and descriptive differences', '', '| Measure | A | B |', '| --- | ---: | ---: |']
    for name in ('resolved', 'total_tokens', 'total_seconds', 'tokens_per_resolved', 'seconds_per_resolved'):
        out.append(f"| {name.replace('_', ' ')} | {cell(m['A']['all'][name])} | {cell(m['B']['all'][name])} |")
    out += [f"| Requests with fully reported tokens | {telemetry['A']['fully_reported_token_requests']} | "
            f"{telemetry['B']['fully_reported_token_requests']} |", '',
            'Token sums are observed/model-reported consumption. If a backend failure has partial telemetry,',
            'its missing tokens are not invented: that variant\'s total and token-based efficiency/incremental',
            'ratios are lower bounds. Conservative controller budget charges are separate admission accounting,',
            'not measured consumption. Completeness is recorded in `reports/phase5_telemetry.json`.']
    out += ['', '| B minus A | all | bridge | comparison |', '| --- | ---: | ---: | ---: |']
    for name in e['differences']['all']:
        out.append(f"| {name.replace('_', ' ')} | " + ' | '.join(cell(e['differences'][s][name]) for s in ('all', 'bridge', 'comparison')) + ' |')
    out += ['', 'Incremental tokens per additional resolution are defined only for a positive difference in resolved',
            'questions. A missing value means this denominator is not positive. Tokens and runtime are measured',
            'resource proxies; there is no invented monetary API cost. Total time sums request durations and excludes setup.', '',
            '## Agent evaluation', '', '| Metric | all | bridge | comparison |', '| --- | ---: | ---: | ---: |']
    for name in ('successful_tool_call_rate', 'repeated_query_rate', 'invalid_action_rate', 'search_limit_hit_rate',
                 'llm_call_limit_hit_rate', 'timeout_count', 'token_budget_violation_count', 'mean_agent_steps'):
        out.append(f"| {name.replace('_', ' ')} | " + ' | '.join(cell(m['B'][s]['trajectory'][name]) for s in ('all', 'bridge', 'comparison')) + ' |')
    out += ['', '| Termination reason | count |', '| --- | ---: |']
    out += [f'| {reason} | {count} |' for reason, count in m['B']['all']['trajectory']['termination_reasons'].items()]
    out += ['', 'Repeated proposals consume LLM budget but are not executed again. Invalid-action rate includes',
            'rejected repetitions; it is distinct from the invalid-final-output rate. Limit flags include successful',
            'answers on the final allowed call and therefore do not imply failure.', '',
            '## Paired outcomes and error analysis', '', '| Outcome | all | bridge | comparison |', '| --- | ---: | ---: | ---: |']
    for name in e['comparison']['all']['outcomes']:
        out.append(f"| {name.replace('_', ' ')} | " + ' | '.join(str(len(e['comparison'][s]['outcomes'][name])) for s in ('all', 'bridge', 'comparison')) + ' |')
    out += ['', '| Failure attribution | A | B |', '| --- | ---: | ---: |']
    for name in ('success', 'retrieval_failure', 'context_construction_failure', 'generation_failure', 'operational_failure'):
        out.append(f"| {name} | {m['A']['all']['attribution'].get(name, 0)} | {m['B']['all']['attribution'].get(name, 0)} |")
    out += ['', '| Evidence recovery measure | count |', '| --- | ---: |']
    out += [f'| {name.replace("_", " ")} | {value} |' for name, value in e['comparison']['all'].items() if name != 'outcomes']
    out += [f"| Later B searches recovered full support missing after its first search | {e['later_searches_recovered_full_support']} |", '',
            'These descriptive overlaps do not establish that additional search caused an improvement.', '',
            '## Representative observable trajectories', '']
    a = {r['question_id']: r for r in json.loads((directory / 'predictions_A.json').read_bytes())}
    b = {r['question_id']: r for r in json.loads((directory / 'predictions_B.json').read_bytes())}
    selected = []
    for name, identifiers in e['comparison']['all']['outcomes'].items():
        selected += [(name, identifier) for identifier in identifiers[:1]]
    repeated = [r for r in b.values() if r['type'] == 'bridge' and not r['resolved'] and r['repeated_queries']]
    selected += [('unsuccessful bridge with repeated query', r['question_id']) for r in repeated[:2]]
    for name, identifier in selected:
        left, right = a[identifier], b[identifier]
        out += [f"**{name.replace('_', ' ')}** (`{identifier}`): {clean(right['question'])}", '',
                f"Gold: {clean(right['gold_answer'])}. A: {clean(left['answer'] or left['status'])}; "
                f"B: {clean(right['answer'] or right['status'])}. Attribution B: {right['attribution']}.", '']
        for step in right['trajectory']:
            tool = step['tool']
            out.append(f"- Step {step['step']}: {step['action'] or 'invalid'}; "
                       f"{clean(step['query'] or '')}; {step['action_status']}; "
                       f"{clean(step['action_error'] or '')}; new documents {tool['new_documents'] if tool else 0}.")
        out.append('')
    out += ['## MLflow tracking and preservation', '',
            'Persistent local SQLite database `.mlflow/mlflow.db`, local artifact directory `.mlflow/artifacts`.',
            'MLflow 3.7.0 is locked with SQLAlchemy 2.0 (<2.1): the initially resolved SQLAlchemy 2.1 removed an API',
            'required by MLflow, detected by the real SQLite test and corrected before pipeline freezing or pilot access.',
            'MLflow installation also constrained PyArrow to 22.0.0. All pinned inference package versions are unchanged;',
            'the full suite was rerun after installation. No model training/registration or network tracking service.', '',
            '| Experiment | Variant | Run ID |', '| --- | --- | --- |']
    for run in tracking['pilot_runs'] + development['runs']:
        out.append(f"| {run['experiment_name']} | {run['variant']} | `{run['run_id']}` |")
    out += ['', 'Start the local UI with the README command, then use the experiment/run identifiers above.',
            'Eight historical retrieval/development runs are imported into `O2_RAG_Development`, including both',
            'pre-correction agent runs. They are explicitly historical and never mixed with `O2_RAG_Pilot`.',
            'Predictions, final trajectories, metrics, frozen parameters and reports are logged as artifacts.',
            'Versioned machine-readable results and a consistent SQLite/artifact snapshot live in DVC under',
            '`artifacts/phase5`; large databases and generated outputs are excluded from Git. Restored SQLite',
            'artifact paths refer to the original workspace; use `log-results` to import versioned pilot artifacts',
            'into a fresh local store on another path, without inference. `import-development` restores history.', '',
            '## Smoke, tests and limitations', '',
            f"Saved paired smoke estimate: {smoke['estimated_paired_seconds']:.2f} s for 150 questions per variant. "
            f"Measured paired request time: {m['A']['all']['total_seconds'] + m['B']['all']['total_seconds']:.2f} s.",
            f"Full tests: {validation['tests']['tests']} passed, no failures/errors/skips; includes real Qdrant/Ollama",
            'and real SQLite MLflow write/readback. Metrics, matching IDs, order, freeze hashes, preserved development',
            'artifacts and all 150 standalone B trajectories were independently verified.', '',
            'Strict HotpotQA EM/F1 penalizes aliases, partial answers and some plausible synonymous phrases. Gold',
            'answers were not edited; representative questionable/partial outcomes must be read in that light.',
            'A valid citation ID does not prove factual support. The global corpus is transductive as defined in Phase 1.',
            'Single-host background load, limited RAM and native scheduling affect latency. Temperature zero and a',
            'fixed seed do not guarantee identical GPU output. Timed-out native/server work may finish later, but',
            'cannot mutate the finished request/evidence. Unknown failed-call tokens are partial, not fabricated.', '',
            f"Optional consistency study skipped: {freeze['protocol']['consistency_evaluation']['reason']}", '',
            '## Inputs for Phase 6, without power analysis', '',
            f"Baseline resolution {m['A']['all']['resolution_rate']:.6f}; challenger {m['B']['all']['resolution_rate']:.6f}; "
            f"observed difference {e['differences']['all']['resolution_difference_pp']:.4f} percentage points.",
            'Full per-question latency/token distributions, percentiles and type-specific effects are saved as',
            '`phase6_inputs.json` in the pilot artifact directory. Use these as descriptive inputs for later sample',
            'size and guardrail work. No final power analysis, randomized traffic, hypothesis test or shipping decision.', '',
            'Setup references: [MLflow SQLite tracking](https://mlflow.org/docs/latest/tracking/tutorials/local-database/),',
            '[MLflow artifact stores](https://mlflow.org/docs/latest/tracking/artifact-stores/).', '']
    notes = ROOT / 'reports/phase5_notes.md'
    if notes.exists():
        out += [notes.read_text(encoding='utf-8').strip(), '']
    (ROOT / 'reports/phase5_offline_evaluation.md').write_text('\n'.join(out), encoding='utf-8', newline='\n')
    print('Wrote reports/phase5_offline_evaluation.md')


if __name__ == '__main__':
    main()
