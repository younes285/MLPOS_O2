"""Global-corpus retrieval: evaluation annotations never enter this module."""
import hashlib
import json
from pathlib import Path
import re
import time
import uuid

import numpy as np
from rank_bm25 import BM25Okapi
from qdrant_client import QdrantClient, models


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tokens(text):
    return re.findall(r'\w+', text.lower())


def point_id(chunk_id):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, 'o2:' + chunk_id))


def query_check(query, top_k):
    if not isinstance(query, str) or not query.strip():
        raise ValueError('query must be a nonempty string')
    if type(top_k) is not int or not 1 <= top_k <= 100:
        raise ValueError('top_k must be an integer between 1 and 100')


def rrf(rankings, constant=60):
    if constant <= 0:
        raise ValueError('RRF constant must be positive')
    scores = {}
    for ranking in rankings:
        for rank, identifier in enumerate(dict.fromkeys(ranking), 1):
            scores[identifier] = scores.get(identifier, 0.0) + 1 / (constant + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def validate_vectors(vectors, rows, dimension):
    if vectors.shape != (rows, dimension) or not np.isfinite(vectors).all():
        raise ValueError('Invalid embedding dimensions or values')
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
        raise ValueError('Embeddings must be normalized')


def chunk_corpus(corpus, tokenizer, limit=512):
    """No tokenizer truncation: greedily pack sentences; split oversized sentences by words."""
    chunks = []
    for doc in corpus:
        doc_start = len(chunks)
        title = ' | '.join(doc['titles'])
        if len(tokenizer.encode(title + '\n', add_special_tokens=True)) >= limit - 1:
            raise ValueError('Title exceeds embedding context; explicit title policy required')
        current, indices = [], []

        def emit():
            if current:
                text = title + '\n' + ''.join(current)
                identity = hashlib.sha256((doc['document_id'] + str(len(chunks) - doc_start) + json.dumps(indices) + text).encode()).hexdigest()
                chunks.append({'chunk_id': identity, 'document_id': doc['document_id'],
                               'titles': doc['titles'], 'sentence_indices': sorted(set(indices)), 'text': text})

        for sentence in doc['sentences']:
            text = sentence['text']
            if len(tokenizer.encode(title + '\n' + text, add_special_tokens=True)) > limit:
                # Preserve original characters using word/whitespace spans, then character splits if needed.
                parts = re.findall(r'\S+\s*|\s+', text)
            else:
                parts = [text]
            for part in parts:
                fragments = [part]
                if len(tokenizer.encode(title + '\n' + part, add_special_tokens=True)) > limit:
                    fragments = list(part)
                for fragment in fragments:
                    if len(tokenizer.encode(title + '\n' + ''.join(current) + fragment, add_special_tokens=True)) > limit:
                        emit()
                        current, indices = [], []
                    if len(tokenizer.encode(title + '\n' + fragment, add_special_tokens=True)) > limit:
                        raise ValueError('Cannot fit text fragment')
                    current.append(fragment)
                    indices.append(sentence['index'])
        emit()
    if len({c['chunk_id'] for c in chunks}) != len(chunks):
        raise ValueError('Duplicate chunk identity')
    return chunks


class RetrievalError(RuntimeError):
    pass


class Retriever:
    def __init__(self, chunks, encoder, client, collection, config, mode='dense'):
        if mode not in ('dense', 'hybrid'):
            raise ValueError('Unknown retrieval configuration')
        self.chunks = {c['chunk_id']: c for c in chunks}
        self.encoder, self.client, self.collection, self.config, self.mode = encoder, client, collection, config, mode
        self.documents = {}
        for c in chunks:
            self.documents.setdefault(c['document_id'], []).append(c)
        self.ids = sorted(self.documents)
        # BM25 scores full paragraphs, so chunking cannot inflate lexical document ranks.
        self.bm25 = BM25Okapi([tokens(' | '.join(self.documents[i][0]['titles']) + '\n' +
            ''.join(c['text'].split('\n', 1)[-1] for c in self.documents[i])) for i in self.ids])

    def search(self, query, top_k=8):
        start = time.perf_counter()
        query_check(query, top_k)
        if hasattr(self.encoder, 'tokenizer') and len(self.encoder.tokenizer.encode(self.config['query_prefix'] + query)) > self.config['max_tokens']:
            raise ValueError('Query exceeds embedding context')
        try:
            vector = self.encoder.encode([self.config['query_prefix'] + query], normalize_embeddings=True)
            validate_vectors(np.asarray(vector), 1, self.config['dimension'])
            # Group at original-document level before fusion/evaluation.
            groups = self.client.query_points_groups(collection_name=self.collection, query=vector[0].tolist(),
                group_by='document_id', group_size=1,
                limit=top_k if self.mode == 'dense' else max(top_k, self.config['dense_candidates']),
                with_payload=True).groups
            dense = [(g.hits[0].payload['document_id'], g.hits[0].score, g.hits[0].payload['chunk_id']) for g in groups]
            dense_by_id = {i: (s, c) for i, s, c in dense}
            if self.mode == 'hybrid':
                scores = self.bm25.get_scores(tokens(query))
                lexical = sorted(range(len(self.ids)), key=lambda i: (-scores[i], self.ids[i]))
                lexical = [self.ids[i] for i in lexical if scores[i] > 0][:self.config['bm25_candidates']]
                ranking = rrf([[i for i, _, _ in dense], lexical], self.config['rrf_constant'])
            else:
                ranking = [(i, s) for i, s, _ in dense]
            results = []
            for rank, (identifier, score) in enumerate(ranking[:top_k], 1):
                chunk = self.chunks[dense_by_id[identifier][1]] if identifier in dense_by_id else self.documents[identifier][0]
                results.append({'document_id': identifier, 'title': chunk['titles'][0], 'titles': chunk['titles'],
                    'text': chunk['text'], 'rank': rank, 'score': float(score),
                    'metadata': {'chunk_id': chunk['chunk_id'], 'sentence_indices': chunk['sentence_indices'],
                                 'collection': self.collection, 'mode': self.mode}})
            elapsed = (time.perf_counter() - start) * 1000
            for result in results:
                result['metadata']['latency_ms'] = elapsed
            self.last_latency_ms = elapsed
            return results
        except Exception as error:
            raise RetrievalError('Retrieval service or embedding operation failed') from error


def index(client, collection, chunks, vectors, dimension):
    validate_vectors(vectors, len(chunks), dimension)
    if not client.collection_exists(collection):
        client.create_collection(collection, vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE))
        client.create_payload_index(collection, 'document_id', models.PayloadSchemaType.KEYWORD)
    info = client.get_collection(collection)
    if info.config.params.vectors.size != dimension or info.config.params.vectors.distance != models.Distance.COSINE:
        raise ValueError('Incompatible existing vector collection')
    for start in range(0, len(chunks), 256):
        client.upsert(collection, points=[models.PointStruct(id=point_id(c['chunk_id']), vector=v.tolist(), payload=c)
                                        for c, v in zip(chunks[start:start+256], vectors[start:start+256])], wait=True)
    if client.count(collection, exact=True).count != len(chunks):
        raise ValueError('Unexpected index point coverage')
    found = set()
    offset = None
    while True:
        points, offset = client.scroll(collection, limit=256, offset=offset, with_vectors=False, with_payload=True)
        for p in points:
            if str(p.id) != point_id(p.payload['chunk_id']):
                raise ValueError('Invalid point/document mapping')
            found.add(p.payload['chunk_id'])
        if offset is None:
            break
    if found != {c['chunk_id'] for c in chunks}:
        raise ValueError('Incomplete index mapping')
