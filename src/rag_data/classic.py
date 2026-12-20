"""Variant A: one retrieval, one generation. Evaluation annotations never enter this module."""
import json
import socket
import time
import urllib.error
import urllib.request

STATUSES = ('answered', 'refused', 'invalid_output', 'timeout', 'llm_error', 'retrieval_error',
            'context_error', 'invalid_request')
OUTPUT_SCHEMA = {
    'type': 'object',
    'properties': {'status': {'type': 'string', 'enum': ['answered', 'insufficient_evidence']},
                   'answer': {'type': 'string'},
                   'citations': {'type': 'array', 'items': {'type': 'string'}}},
    'required': ['status', 'answer', 'citations']}


class LLMError(RuntimeError):
    pass


class LLMTimeout(LLMError):
    pass


class ContextError(ValueError):
    pass


class OutputError(ValueError):
    pass


class OllamaClient:
    """Non-streaming Ollama chat client. It never retries, preserving the single-call baseline."""

    def __init__(self, config):
        self.config = config
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.config['url'] + path, data, {'Content-Type': 'application/json'})
        try:
            with self.opener.open(request, timeout=self.config['timeout_seconds']) as response:
                return json.loads(response.read())
        except (TimeoutError, socket.timeout) as error:
            raise LLMTimeout('Ollama request timed out') from error
        except urllib.error.URLError as error:
            if isinstance(error.reason, (TimeoutError, socket.timeout)):
                raise LLMTimeout('Ollama request timed out') from error
            raise LLMError(f'Ollama request failed: {error}') from error
        except (OSError, ValueError) as error:
            raise LLMError(f'Ollama request failed: {type(error).__name__}') from error

    def chat(self, messages):
        c = self.config
        return self.request('/api/chat', {
            'model': c['model'], 'messages': messages, 'stream': False, 'format': OUTPUT_SCHEMA,
            'keep_alive': c['keep_alive'],
            'options': {'temperature': c['temperature'], 'seed': c['seed'],
                        'num_ctx': c['context_window'], 'num_predict': c['max_output_tokens']}})


def render(prompt, documents, question):
    # JSON encoding keeps document text from forging a record boundary or a new prompt section.
    evidence = '\n'.join(json.dumps({'id': d['citation_id'], 'title': d['title'], 'text': d['text']},
                                    ensure_ascii=False) for d in documents)
    # Split on placeholders once, so braces or placeholder text inside the data are never expanded.
    before, rest = prompt['user'].split('{evidence}')
    middle, after = rest.split('{question}')
    return [{'role': 'system', 'content': prompt['system']},
            {'role': 'user', 'content': before + evidence + middle + question + after}]


def build_context(question, results, prompt, config, count_tokens):
    """Add whole documents in rank order. One that does not fit is skipped and recorded, never cut."""
    context, llm = config['context'], config['llm']

    def size(documents):
        return (sum(count_tokens(m['content']) for m in render(prompt, documents, question))
                + context['template_overhead_tokens'])

    base = size([])
    limit = min(llm['context_window'] - llm['max_output_tokens'], base + context['evidence_token_budget'])
    if base > limit:
        raise ContextError('Instructions and question exceed the context window')
    supplied, excluded, used = [], [], base
    for result in results:
        body = result['text']
        prefix = ' | '.join(result['titles']) + '\n'
        document = {'citation_id': f"D{result['rank']}", 'document_id': result['document_id'],
                    'title': result['title'], 'text': body[len(prefix):] if body.startswith(prefix) else body,
                    'rank': result['rank'], 'sentence_indices': result['metadata']['sentence_indices']}
        total = size(supplied + [document])
        if total > limit:
            excluded.append({k: document[k] for k in ('citation_id', 'document_id', 'rank')}
                            | {'reason': 'token_budget'})
        else:
            supplied.append(document)
            used = total
    if not supplied:
        raise ContextError('No retrieved document fits the context budget')
    return {'messages': render(prompt, supplied, question), 'supplied': supplied, 'excluded': excluded,
            'estimated_input_tokens': used, 'input_token_limit': limit}


def validate_output(raw, supplied_ids):
    try:
        value = json.loads(raw)
    except (TypeError, ValueError) as error:
        raise OutputError('malformed_json') from error
    if not isinstance(value, dict) or set(value) != {'status', 'answer', 'citations'}:
        raise OutputError('schema_mismatch')
    status, answer, citations = value['status'], value['answer'], value['citations']
    if (status not in ('answered', 'insufficient_evidence') or not isinstance(answer, str)
            or not isinstance(citations, list) or not all(isinstance(c, str) for c in citations)):
        raise OutputError('schema_mismatch')
    if status == 'insufficient_evidence':
        return 'refused', '', []
    if not answer.strip():
        raise OutputError('empty_answer')
    if not citations:
        raise OutputError('unsupported_answer_without_citations')
    if not set(citations) <= set(supplied_ids):
        raise OutputError('citation_not_supplied')
    return 'answered', answer.strip(), list(dict.fromkeys(citations))


class ClassicRAG:
    def __init__(self, retriever, llm, prompt, config, count_tokens, top_k=8):
        self.retriever, self.llm, self.prompt, self.config = retriever, llm, prompt, config
        self.count_tokens, self.top_k = count_tokens, top_k

    def answer(self, question):
        start = time.perf_counter()
        r = {'question': question, 'status': None, 'error': None, 'answer': '', 'citations': [],
             'cited_document_ids': [], 'raw_output': None, 'retrieved_document_ids': [],
             'supplied_documents': [], 'excluded_documents': [], 'prompt_version': self.prompt['version'],
             'retrieval_latency_ms': None, 'generation_latency_ms': None, 'input_tokens': None,
             'output_tokens': None, 'total_tokens': None, 'token_source': None,
             'estimated_input_tokens': None, 'retrieval_calls': 0, 'llm_calls': 0}

        def finish(status, error=None):
            r.update(status=status, error=error, end_to_end_latency_ms=(time.perf_counter() - start) * 1000)
            return r

        if not isinstance(question, str) or not question.strip():
            return finish('invalid_request', 'question must be a nonempty string')
        r['retrieval_calls'] = 1
        mark = time.perf_counter()
        try:
            results = self.retriever.search(question, self.top_k)
        except ValueError as error:
            return finish('invalid_request', str(error))
        except Exception as error:
            return finish('retrieval_error', f'{type(error).__name__}: {error}')
        finally:
            r['retrieval_latency_ms'] = (time.perf_counter() - mark) * 1000
        r['retrieved_document_ids'] = [d['document_id'] for d in results]
        if not results:
            return finish('retrieval_error', 'empty retrieval result')
        try:
            context = build_context(question, results, self.prompt, self.config, self.count_tokens)
        except ContextError as error:
            return finish('context_error', str(error))
        r['supplied_documents'] = [{k: d[k] for k in ('citation_id', 'document_id', 'title', 'rank',
                                                      'sentence_indices')} for d in context['supplied']]
        r['excluded_documents'] = context['excluded']
        r['estimated_input_tokens'] = context['estimated_input_tokens']
        r['llm_calls'] = 1
        mark = time.perf_counter()
        try:
            response = self.llm.chat(context['messages'])
        except LLMTimeout as error:
            return finish('timeout', str(error))
        except LLMError as error:
            return finish('llm_error', str(error))
        finally:
            r['generation_latency_ms'] = (time.perf_counter() - mark) * 1000
        if not isinstance(response, dict) or not isinstance(response.get('message'), dict):
            return finish('llm_error', 'unexpected Ollama response')
        r['raw_output'] = response['message'].get('content')
        counts = response.get('prompt_eval_count'), response.get('eval_count')
        if all(type(c) is int for c in counts):
            r.update(input_tokens=counts[0], output_tokens=counts[1], total_tokens=sum(counts),
                     token_source='ollama')
            # Guards against the tokenizer estimate being wrong and Ollama dropping prompt text.
            if counts[0] > self.config['llm']['context_window'] - self.config['llm']['max_output_tokens']:
                return finish('context_error', 'reported prompt tokens exceed the input limit')
        if response.get('done_reason') == 'length':
            return finish('invalid_output', 'output_token_limit')
        by_citation = {d['citation_id']: d['document_id'] for d in context['supplied']}
        try:
            status, r['answer'], r['citations'] = validate_output(r['raw_output'], by_citation)
        except OutputError as error:
            return finish('invalid_output', str(error))
        r['cited_document_ids'] = [by_citation[c] for c in r['citations']]
        return finish(status)
