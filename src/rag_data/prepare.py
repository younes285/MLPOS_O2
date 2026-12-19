"""Download, stratify, build a shared corpus, validate and fingerprint HotpotQA."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import urllib.request
import pyarrow.parquet as pq

REVISION = '1908d6afbbead072334abe2965f91bd2709910ab'
URL = f'https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/{REVISION}/distractor/validation-00000-of-00001.parquet'
SIZES = {'development': 50, 'pilot': 150, 'candidate_pool': 4000}
TYPES = ('bridge', 'comparison')


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_raw(rows, check_support_availability=True):
    require(isinstance(rows, list) and bool(rows), 'Expected nonempty record list')
    ids = set()
    for q in rows:
        require(isinstance(q, dict), 'Invalid question record')
        for field in ('_id', 'question', 'answer'):
            require(isinstance(q.get(field), str) and bool(q[field].strip()), f'Invalid {field}')
        require(q['_id'] not in ids, 'Duplicate question ID')
        ids.add(q['_id'])
        require(q.get('type') in TYPES, 'Invalid question type')
        require(isinstance(q.get('context'), list) and bool(q['context']), 'Invalid context')
        titles = {}
        for paragraph in q['context']:
            require(isinstance(paragraph, list) and len(paragraph) == 2, 'Invalid paragraph')
            title, sentences = paragraph
            require(isinstance(title, str) and bool(title.strip()), 'Invalid title')
            require(title not in titles, 'Ambiguous context title')
            require(isinstance(sentences, list) and bool(sentences), 'Invalid sentences')
            require(all(isinstance(s, str) for s in sentences) and bool(''.join(sentences).strip()), 'Empty paragraph')
            titles[title] = sentences
        require(isinstance(q.get('supporting_facts'), list) and bool(q['supporting_facts']), 'Invalid supporting facts')
        for fact in q['supporting_facts']:
            require(isinstance(fact, list) and len(fact) == 2, 'Invalid fact')
            title, index = fact
            require(isinstance(title, str) and type(index) is int and index >= 0, 'Invalid supporting reference')
            if check_support_availability:
                require(title in titles and index < len(titles[title]), 'Unavailable supporting sentence')


def eligible_questions(rows):
    """Audit malformed upstream references, without repairing or discarding raw data."""
    validate_raw(rows, check_support_availability=False)
    eligible, excluded = [], []
    for q in rows:
        contexts = dict(q['context'])
        invalid = [{'title': t, 'sentence_index': i, 'available_sentences': len(contexts.get(t, []))}
                   for t, i in q['supporting_facts'] if t not in contexts or i >= len(contexts[t])]
        if invalid:
            excluded.append({'question_id': q['_id'], 'type': q['type'], 'reason': 'Unavailable supporting sentence', 'invalid_facts': invalid})
        else:
            eligible.append(q)
    return eligible, sorted(excluded, key=lambda q: q['question_id'])


def allocate(counts, n):
    """Hamilton largest remainder allocation, with stable type tie breaking."""
    total = sum(counts.values())
    require(total >= n, 'Insufficient records')
    quotas = {t: n * counts[t] // total for t in TYPES}
    order = sorted(TYPES, key=lambda t: (-(n * counts[t] % total), t))
    for t in order[:n - sum(quotas.values())]:
        quotas[t] += 1
    return quotas


def split_questions(rows, seed=42, sizes=None):
    sizes = SIZES if sizes is None else sizes
    validate_raw(rows)
    rng = random.Random(seed)
    groups = {t: sorted((q for q in rows if q['type'] == t), key=lambda q: q['_id']) for t in TYPES}
    selected = allocate({t: len(g) for t, g in groups.items()}, sum(sizes.values()))
    for t in TYPES:
        rng.shuffle(groups[t])
        groups[t] = groups[t][:selected[t]]
    result = {}
    for name, size in sizes.items():
        quotas = allocate({t: len(g) for t, g in groups.items()}, size)
        batch = []
        for t in TYPES:
            batch.extend(groups[t][:quotas[t]])
            groups[t] = groups[t][quotas[t]:]
        result[name] = sorted(batch, key=lambda q: q['_id'])
    return result


def build_corpus(splits):
    documents, questions = {}, {}
    before = 0
    for name, batch in splits.items():
        questions[name] = []
        for q in batch:
            mapping = {}
            for title, sentences in q['context']:
                before += 1
                # Exact sentence-array identity preserves original boundaries and indices.
                content_hash = digest(sentences)
                doc_id = 'doc_' + content_hash
                doc = documents.setdefault(doc_id, {'document_id': doc_id, 'content_hash': content_hash,
                    'titles': [], 'sentences': [{'index': i, 'text': s} for i, s in enumerate(sentences)]})
                if title not in doc['titles']:
                    doc['titles'].append(title)
                mapping[title] = doc_id
            questions[name].append({'question_id': q['_id'], 'question': q['question'],
                'answer': q['answer'], 'type': q['type'], 'document_ids': sorted(set(mapping.values())),
                'supporting_facts': [{'title': title, 'sentence_index': index, 'document_id': mapping[title]}
                                     for title, index in q['supporting_facts']]})
    for doc in documents.values():
        doc['titles'].sort()
    return questions, sorted(documents.values(), key=lambda d: d['document_id']), before


def validate_prepared(questions, corpus, sizes=None):
    sizes = SIZES if sizes is None else sizes
    require(set(questions) == set(sizes), 'Invalid split names')
    docs = {d['document_id']: d for d in corpus}
    require(len(docs) == len(corpus), 'Duplicate corpus ID')
    hashes, ids = set(), set()
    for d in corpus:
        require(set(d) == {'document_id', 'content_hash', 'titles', 'sentences'}, 'Invalid corpus schema')
        require(d['titles'] and all(isinstance(t, str) and t.strip() for t in d['titles']), 'Invalid titles')
        require(d['sentences'] and all(s['index'] == i and isinstance(s['text'], str) for i, s in enumerate(d['sentences'])), 'Invalid sentence schema')
        h = digest([s['text'] for s in d['sentences']])
        require(h == d['content_hash'] and d['document_id'] == 'doc_' + h, 'Invalid document hash')
        require(h not in hashes, 'Duplicate corpus content')
        hashes.add(h)
    total_facts = 0
    used = set()
    for name, batch in questions.items():
        require(len(batch) == sizes[name], 'Incorrect split size')
        for q in batch:
            require(set(q) == {'question_id', 'question', 'answer', 'type', 'document_ids', 'supporting_facts'}, 'Invalid question schema')
            require(isinstance(q['question_id'], str) and bool(q['question_id']), 'Invalid question ID')
            require(q['question_id'] not in ids, 'Question overlap or duplicate ID')
            ids.add(q['question_id'])
            require(q['type'] in TYPES, 'Invalid question type')
            require(all(isinstance(q[f], str) and q[f].strip() for f in ('question', 'answer')), 'Empty question or answer')
            require(bool(q['document_ids']) and len(set(q['document_ids'])) == len(q['document_ids']), 'Invalid associated documents')
            require(set(q['document_ids']) <= docs.keys(), 'Missing associated document')
            used.update(q['document_ids'])
            require(bool(q['supporting_facts']), 'Missing supporting facts')
            for fact in q['supporting_facts']:
                require(set(fact) == {'title', 'sentence_index', 'document_id'}, 'Invalid fact schema')
                require(fact['document_id'] in q['document_ids'], 'Missing supporting document')
                d = docs[fact['document_id']]
                require(fact['title'] in d['titles'], 'Missing supporting title')
                require(type(fact['sentence_index']) is int and 0 <= fact['sentence_index'] < len(d['sentences']), 'Invalid supporting index')
                total_facts += 1
    require(used == docs.keys(), 'Unassociated corpus documents')
    return {'supporting_facts': total_facts, 'available_supporting_facts': total_facts, 'coverage': 1.0}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode(value) + b'\n')


def load_raw(path):
    """Adapt the official mirror's columnar schema without altering raw bytes."""
    rows = pq.read_table(path).to_pylist()
    return [{'_id': q['id'], 'question': q['question'], 'answer': q['answer'], 'type': q['type'],
             'context': [[title, sentences] for title, sentences in zip(q['context']['title'], q['context']['sentences'], strict=True)],
             'supporting_facts': [[title, index] for title, index in zip(q['supporting_facts']['title'], q['supporting_facts']['sent_id'], strict=True)]}
            for q in rows]


def prepare(root):
    raw_path = root / 'data/raw/validation-00000-of-00001.parquet'
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if not raw_path.exists():
        temporary = raw_path.with_suffix('.download')
        with urllib.request.urlopen(URL, timeout=120) as response:
            temporary.write_bytes(response.read())
        validate_raw(load_raw(temporary), check_support_availability=False)
        temporary.replace(raw_path)
    raw_hash = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    source_path = root / 'source.json'
    if source_path.exists():
        require(json.loads(source_path.read_bytes())['sha256'] == raw_hash, 'Raw source hash mismatch')
    rows = load_raw(raw_path)
    eligible, exclusions = eligible_questions(rows)
    splits = split_questions(eligible)
    questions, corpus, before = build_corpus(splits)
    coverage = validate_prepared(questions, corpus)
    # Repeat from reversed input to check independence from input ordering.
    repeat = build_corpus(split_questions(list(reversed(eligible))))
    require((questions, corpus, before) == repeat, 'Seed 42 reproducibility failed')
    source = {'url': URL, 'homepage': 'https://hotpotqa.github.io/', 'revision': REVISION,
        'repository': 'hotpotqa/hotpot_qa', 'configuration': 'distractor', 'split': 'validation',
        'sha256': raw_hash, 'license': 'CC-BY-SA-4.0', 'license_url': 'https://creativecommons.org/licenses/by-sa/4.0/',
        'original_question_count': len(rows), 'original_bytes': raw_path.stat().st_size}
    write_json(source_path, source)
    write_json(root / 'reports/source_exclusions.json', exclusions)
    for name, batch in questions.items():
        write_json(root / f'data/processed/{name}.json', batch)
    write_json(root / 'data/processed/corpus.json', corpus)
    fingerprints = {'raw_sha256': raw_hash}
    for path in sorted((root / 'data/processed').glob('*.json')):
        fingerprints[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    fingerprints['dataset_sha256'] = digest(fingerprints)
    summary = {'source': source, 'seed': 42, 'selected_questions': sum(map(len, questions.values())),
        'original_type_distribution': dict(Counter(q['type'] for q in rows)),
        'eligible_question_count': len(eligible), 'excluded_question_count': len(exclusions),
        'eligible_type_distribution': dict(Counter(q['type'] for q in eligible)),
        'splits': {name: {'count': len(batch), 'types': dict(Counter(q['type'] for q in batch))} for name, batch in questions.items()},
        'paragraphs_before_deduplication': before, 'paragraphs_after_deduplication': len(corpus),
        'unique_documents': len(corpus), 'unique_wikipedia_titles': len({t for d in corpus for t in d['titles']}),
        'supporting_document_coverage': coverage, 'fingerprints': fingerprints, 'reproducible_seed_42': True}
    write_json(root / 'reports/dataset_summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('.'))
    prepare(parser.parse_args().root)
