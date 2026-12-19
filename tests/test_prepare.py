from copy import deepcopy
import pytest
from rag_data.prepare import allocate, build_corpus, split_questions, validate_prepared, validate_raw


@pytest.fixture
def rows():
    return [{'_id': str(i), 'question': f'Question {i}?', 'answer': 'answer',
             'type': 'comparison' if i % 4 == 0 else 'bridge',
             'context': [['Shared', ['First.', ' Second.']], [f'Title {i}', [f'Paragraph {i}.']]],
             'supporting_facts': [['Shared', 1]]} for i in range(40)]


SIZES = {'development': 2, 'pilot': 6, 'candidate_pool': 12}


def test_split_sizes_stratification_reproducibility(rows):
    splits = split_questions(rows, sizes=SIZES)
    assert splits == split_questions(rows[::-1], sizes=SIZES)
    assert splits != split_questions(rows, seed=43, sizes=SIZES)
    assert {k: len(v) for k, v in splits.items()} == SIZES
    all_rows = [q for batch in splits.values() for q in batch]
    assert len({q['_id'] for q in all_rows}) == 20
    assert sum(q['type'] == 'comparison' for q in all_rows) == 5
    for batch in splits.values():
        assert abs(sum(q['type'] == 'comparison' for q in batch) - len(batch) / 4) <= 1


def test_allocation():
    assert allocate({'bridge': 30, 'comparison': 10}, 20) == {'bridge': 15, 'comparison': 5}
    with pytest.raises(ValueError, match='Insufficient'):
        allocate({'bridge': 1, 'comparison': 0}, 2)


def test_upstream_annotation_exclusion(rows):
    from rag_data.prepare import eligible_questions
    rows[0]['supporting_facts'] = [['Shared', 902]]
    eligible, excluded = eligible_questions(rows)
    assert len(eligible) == 39
    assert excluded == [{'question_id': '0', 'type': 'comparison',
        'reason': 'Unavailable supporting sentence',
        'invalid_facts': [{'title': 'Shared', 'sentence_index': 902, 'available_sentences': 2}]}]
    assert rows[0]['supporting_facts'][0][1] == 902


def test_corpus_deduplication_mapping_and_content(rows):
    splits = split_questions(rows, sizes=SIZES)
    questions, corpus, before = build_corpus(splits)
    assert before == 40
    assert len(corpus) == 21
    assert validate_prepared(questions, corpus, SIZES)['coverage'] == 1.0
    assert all(set(d) == {'document_id', 'content_hash', 'titles', 'sentences'} for d in corpus)
    assert all(q['supporting_facts'][0]['sentence_index'] == 1 for batch in questions.values() for q in batch)
    assert build_corpus(dict(reversed(list(splits.items()))))[1] == corpus


def test_title_aliases(rows):
    rows[0]['context'].append(['Alias', ['First.', ' Second.']])
    questions, corpus, _ = build_corpus({'test': rows[:1]})
    shared = next(d for d in corpus if 'Shared' in d['titles'])
    assert shared['titles'] == ['Alias', 'Shared']
    assert validate_prepared(questions, corpus, {'test': 1})['coverage'] == 1.0


@pytest.mark.parametrize('mutation', ['duplicate_id', 'empty_question', 'empty_answer', 'type', 'missing_support', 'index', 'context'])
def test_invalid_raw(rows, mutation):
    if mutation == 'duplicate_id':
        rows[1]['_id'] = rows[0]['_id']
    elif mutation.startswith('empty_'):
        rows[0][mutation.removeprefix('empty_')] = ' '
    elif mutation == 'type':
        rows[0]['type'] = 'other'
    elif mutation == 'missing_support':
        rows[0]['supporting_facts'] = [['Missing', 0]]
    elif mutation == 'index':
        rows[0]['supporting_facts'] = [['Shared', 99]]
    else:
        rows[0]['context'] = []
    with pytest.raises(ValueError):
        validate_raw(rows)


@pytest.mark.parametrize('mutation', ['overlap', 'size', 'missing_document', 'duplicate_document', 'hash', 'empty_answer', 'type', 'fact_index', 'fact_title'])
def test_invalid_prepared(rows, mutation):
    questions, corpus, _ = build_corpus(split_questions(rows, sizes=SIZES))
    q = questions['development'][0]
    if mutation == 'overlap':
        questions['pilot'][0] = deepcopy(q)
    elif mutation == 'size':
        questions['pilot'].pop()
    elif mutation == 'missing_document':
        corpus.pop()
    elif mutation == 'duplicate_document':
        corpus.append(deepcopy(corpus[0]))
    elif mutation == 'hash':
        corpus[0]['sentences'][0]['text'] += 'corruption'
    elif mutation == 'empty_answer':
        q['answer'] = ''
    elif mutation == 'type':
        q['type'] = 'other'
    elif mutation == 'fact_index':
        q['supporting_facts'][0]['sentence_index'] = 999
    else:
        q['supporting_facts'][0]['title'] = 'Missing'
    with pytest.raises(ValueError):
        validate_prepared(questions, corpus, SIZES)


def test_pipeline_roundtrip_and_tamper_detection(rows, tmp_path, monkeypatch):
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq
    from rag_data import prepare as module
    monkeypatch.setattr(module, 'SIZES', SIZES)
    raw = tmp_path / 'data/raw/validation-00000-of-00001.parquet'
    raw.parent.mkdir(parents=True)
    converted = [{'id': q['_id'], 'question': q['question'], 'answer': q['answer'], 'type': q['type'],
        'context': {'title': [p[0] for p in q['context']], 'sentences': [p[1] for p in q['context']]},
        'supporting_facts': {'title': ['Shared'], 'sent_id': [1]}} for q in rows]
    pq.write_table(pa.Table.from_pylist(converted), raw)
    assert module.load_raw(raw) == rows
    module.prepare(tmp_path)
    first = (tmp_path / 'reports/dataset_summary.json').read_bytes()
    module.prepare(tmp_path)
    assert (tmp_path / 'reports/dataset_summary.json').read_bytes() == first
    assert json.loads(first)['selected_questions'] == 20
    source = tmp_path / 'source.json'
    metadata = json.loads(source.read_bytes())
    metadata['sha256'] = 'invalid'
    source.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='hash mismatch'):
        module.prepare(tmp_path)
