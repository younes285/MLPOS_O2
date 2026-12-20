"""Offline answer scoring. Only this module sees gold answers, types and supporting facts."""
from collections import Counter
import re
import string

import numpy as np

F1_THRESHOLD = 0.8


def normalize(text):
    """HotpotQA official normalization: lowercase, drop punctuation and articles, squeeze whitespace."""
    text = ''.join(c for c in text.lower() if c not in set(string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def exact_match(prediction, gold):
    return int(normalize(prediction) == normalize(gold))


def f1(prediction, gold):
    p, g = normalize(prediction), normalize(gold)
    if p != g and {p, g} & {'yes', 'no', 'noanswer'}:
        return 0.0
    common = sum((Counter(p.split()) & Counter(g.split())).values())
    if not common:
        return 0.0
    precision, recall = common / len(p.split()), common / len(g.split())
    return 2 * precision * recall / (precision + recall)


def attribute(row, question, resolved):
    """Assign each unresolved request to the first pipeline stage that lost the evidence."""
    if resolved:
        return 'success'
    if row['status'] not in ('answered', 'refused'):
        return 'operational_failure'
    required = {(f['document_id'], f['sentence_index']) for f in question['supporting_facts']}
    if not {d for d, _ in required} <= set(row['retrieved_document_ids']):
        return 'retrieval_failure'
    supplied = {(d['document_id'], s) for d in row['supplied_documents'] for s in d['sentence_indices']}
    return 'generation_failure' if required <= supplied else 'context_construction_failure'


def score(row, question):
    answered = row['status'] == 'answered'
    em = exact_match(row['answer'], question['answer']) if answered else 0
    value = f1(row['answer'], question['answer']) if answered else 0.0
    resolved = em == 1 or value >= F1_THRESHOLD
    gold_docs = {f['document_id'] for f in question['supporting_facts']}
    return {**row, 'question_id': question['question_id'], 'type': question['type'],
            'gold_answer': question['answer'], 'em': em, 'f1': value, 'resolved': resolved,
            'cites_all_gold_documents': answered and gold_docs <= set(row['cited_document_ids']),
            'attribution': attribute(row, question, resolved)}


def summarize(rows):
    def mean(key):
        values = [r[key] for r in rows if r[key] is not None]
        return float(np.mean(values)) if values else None

    def share(test):
        return sum(map(test, rows)) / len(rows)

    generated = [r for r in rows if r['status'] in ('answered', 'invalid_output')]
    bad_citations = ('citation_not_supplied', 'unsupported_answer_without_citations')
    result = {'n': len(rows), 'exact_match': mean('em'), 'f1': mean('f1'),
              'resolution_rate': share(lambda r: r['resolved']),
              'refusal_rate': share(lambda r: r['status'] == 'refused'),
              'invalid_output_rate': share(lambda r: r['status'] == 'invalid_output'),
              'error_rate': share(lambda r: r['status'] not in ('answered', 'refused', 'invalid_output')),
              # Denominator: non-refusal outputs. Valid means nonempty and every ID was supplied.
              'citation_validity': (sum(r['status'] == 'answered' for r in generated) / len(generated)
                                    if generated else None),
              'citation_error_count': sum(r['error'] in bad_citations for r in rows),
              'cites_all_gold_documents_rate': share(lambda r: r['cites_all_gold_documents']),
              'mean_input_tokens': mean('input_tokens'), 'mean_output_tokens': mean('output_tokens'),
              'mean_total_tokens': mean('total_tokens'),
              'token_reported_n': sum(r['total_tokens'] is not None for r in rows),
              'retrieval_calls': sum(r['retrieval_calls'] for r in rows),
              'llm_calls': sum(r['llm_calls'] for r in rows),
              'attribution': dict(sorted(Counter(r['attribution'] for r in rows).items()))}
    for name in ('retrieval', 'generation', 'end_to_end'):
        values = [r[name + '_latency_ms'] for r in rows if r[name + '_latency_ms'] is not None]
        result[name + '_latency_ms'] = ({'mean': float(np.mean(values)), 'median': float(np.median(values)),
                                         'p95': float(np.percentile(values, 95))} if values else None)
    return result


def summarize_slices(rows):
    slices = {'all': rows, **{t: [r for r in rows if r['type'] == t] for t in ('bridge', 'comparison')}}
    return {name: summarize(selected) for name, selected in slices.items() if selected}
