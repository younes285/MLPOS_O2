"""Render reports/phase3_classic_rag.md from measured results only; refuses incomplete evidence."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
NOTES = ROOT / 'reports/phase3_notes.md'


def read(path):
    return json.loads((ROOT / path).read_bytes())


def cell(value):
    if value is None:
        return 'n/a'
    return f'{value:.4f}'.rstrip('0').rstrip('.') if isinstance(value, float) else str(value)


def clean(text):
    return ' '.join(str(text).split()).replace('|', '\\|')


def main():
    e, p = read('reports/phase3_evaluation.json'), read('reports/phase3_predictions.json')
    summary = read('reports/dataset_summary.json')['fingerprints']
    config = read('configs/classic_rag.json')
    rows = e['per_question']
    predictions = {r['question_id']: r for r in p['predictions']}
    if len(rows) != 50 or {r['question_id'] for r in rows} != set(predictions):
        raise ValueError('Expected matching results for all 50 development questions')
    if (e['config'], e['dataset_sha256']) != (config, summary['dataset_sha256']) or p['llm'] != e['llm']:
        raise ValueError('Results do not match the current configuration or dataset')
    if not e['llm']['digest_pinned']:
        raise ValueError('Model digest must be pinned before reporting')
    suites = ET.parse(ROOT / 'artifacts/phase3_tests.xml').getroot().iter('testsuite')
    counts = {k: 0 for k in ('tests', 'failures', 'errors', 'skipped')}
    for suite in suites:
        for key in counts:
            counts[key] += int(suite.get(key, 0))
    if counts['tests'] < 72 or counts['failures'] or counts['errors'] or counts['skipped']:
        raise ValueError(f'Full test run without failures or skips required: {counts}')
    llm, metrics, slices = e['llm'], e['metrics'], list(e['metrics'])
    prompt = read(config['prompt_file'])

    def table(entries):
        lines = ['| Metric | ' + ' | '.join(slices) + ' |', '| --- |' + ' ---: |' * len(slices)]
        return lines + [f'| {name} | ' + ' | '.join(cell(get(metrics[s])) for s in slices) + ' |'
                        for name, get in entries]

    def simple(*keys):
        return [(k.replace('_', ' ').capitalize(), lambda m, k=k: m[k]) for k in keys]

    latency = [(f'{stage.replace("_", "-")} {stat} (ms)', lambda m, a=stage, b=stat: (m[a + '_latency_ms'] or {}).get(b))
               for stage in ('retrieval', 'generation', 'end_to_end') for stat in ('mean', 'median', 'p95')]
    causes = sorted({c for m in metrics.values() for c in m['attribution']})
    out = ['# Phase 3: Classic RAG baseline (Variant A)', '',
           '## Architecture', '',
           'Question → shared retriever → context construction → one LLM call → answer validation.',
           'There is no decomposition, repeated retrieval, tool calling or retry.', '',
           f"Retriever: {e['retrieval']['mode']}, K={e['retrieval']['top_k']}, collection `{e['retrieval']['collection']}`.", '',
           '## LLM configuration', '', '| Setting | Value |', '| --- | --- |']
    out += [f'| {k} | {clean(v)} |' for k, v in {
        'Runtime': f"Ollama {llm['runtime_version']}", 'Model': llm['model'], 'Digest': llm['digest'],
        'Parameters': llm['details'].get('parameter_size'), 'Quantization': llm['details'].get('quantization_level'),
        'Capabilities': ', '.join(llm['capabilities'] or []), **llm['parameters'],
        'Loaded bytes / in VRAM': f"{llm['loaded_bytes']} / {llm['loaded_vram_bytes']}"}.items()]
    out += ['', '## Prompt and context', '', f"Template `{prompt['version']}`, SHA-256 `{e['prompt_sha256']}`.", '',
            '```text', prompt['system'], '', prompt['user'], '```', '',
            f"Evidence budget: {config['context']['evidence_token_budget']} tokens. Whole documents are added in rank",
            'order; one that does not fit is skipped and recorded, never cut. Evidence is JSON-encoded, untrusted data.',
            'The model cites short IDs (`D1`...), which map to corpus document IDs in the saved predictions.', '',
            '## Development results', '', f"Resolution rule: `{e['resolution_rule']}`. {e['conditions']}.",
            f"Estimated runtime {e['estimated_seconds']:.0f} s, measured {e['measured_seconds']:.0f} s.", '']
    out += table(simple('n', 'exact_match', 'f1', 'resolution_rate', 'refusal_rate', 'invalid_output_rate', 'error_rate',
                        'citation_validity', 'cites_all_gold_documents_rate'))
    out += ['', 'Citation validity is the share of non-refusal outputs that passed all output checks, including that every',
            'cited ID was supplied. It does not prove that the cited text supports the answer.', '',
            '## Latency, tokens and calls', '']
    out += table(latency + simple('mean_input_tokens', 'mean_output_tokens', 'mean_total_tokens', 'token_reported_n',
                                  'retrieval_calls', 'llm_calls'))
    out += ['', '## Error analysis', '', 'Each unresolved question goes to the first stage that lost the evidence.', '']
    out += table([(c.replace('_', ' '), lambda m, c=c: m['attribution'].get(c, 0)) for c in causes])
    out += ['', '## Examples', '', '| Outcome | Question | Gold | Answer | Status | Cited titles |', '| --- | --- | --- | --- | --- | --- |']
    for cause in causes:
        for r in [r for r in rows if r['attribution'] == cause][:3]:
            titles = {d['citation_id']: d['title'] for d in predictions[r['question_id']]['supplied_documents']}
            out.append(f"| {cause.replace('_', ' ')} | " + ' | '.join(map(clean, (
                r['question'], r['gold_answer'], r['answer'] or '(none)', r['error'] or r['status'],
                '; '.join(titles[c] for c in r['citations']) or '(none)'))) + ' |')
    out += ['', '## Tests', '', f"{counts['tests']} tests, {counts['failures']} failures, {counts['errors']} errors, "
            f"{counts['skipped']} skipped, including real Ollama and Qdrant integration tests.", '']
    if not NOTES.exists():
        raise ValueError('Write the measured findings and limitations in reports/phase3_notes.md first')
    out += [NOTES.read_text(encoding='utf-8').strip(), '']
    (ROOT / 'reports/phase3_classic_rag.md').write_text('\n'.join(out), encoding='utf-8', newline='\n')
    print('Wrote reports/phase3_classic_rag.md')


if __name__ == '__main__':
    main()
