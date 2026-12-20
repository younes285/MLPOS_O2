"""Variant B: a bounded, framework-free search loop. Evaluation annotations never enter this module."""
import copy
import json
import math
import queue
import re
import threading
import time
import uuid

from rag_data.classic import ContextError, LLMError, LLMTimeout, OllamaClient, OutputError, validate_output

SEARCH_SCHEMA = {'type': 'object', 'properties': {'action': {'type': 'string', 'enum': ['search']},
                                                  'query': {'type': 'string'}},
                 'required': ['action', 'query'], 'additionalProperties': False}
FINAL_SCHEMA = {'type': 'object', 'properties': {'action': {'type': 'string', 'enum': ['final_answer']},
                                                 'answer': {'type': 'string'},
                                                 'citations': {'type': 'array', 'items': {'type': 'string'}}},
                'required': ['action', 'answer', 'citations'], 'additionalProperties': False}
ACTIONS = {'search': {'action', 'query'}, 'final_answer': {'action', 'answer', 'citations'}}


class ActionError(ValueError):
    pass


def bounded_call(operation, timeout):
    """Wait at most timeout. Workers return values only; they never receive controller state.

    An uncooperative library/backend may finish later, but its private result queue is
    abandoned. No callback can publish late evidence or change a finished response.
    """
    if timeout <= 0:
        raise LLMTimeout('execution deadline reached')
    result = queue.Queue(maxsize=1)

    def worker():
        try:
            result.put((True, operation()))
        except Exception as error:
            result.put((False, error))

    threading.Thread(target=worker, daemon=True).start()
    try:
        ok, value = result.get(timeout=timeout)
    except queue.Empty as error:
        raise LLMTimeout('operation exceeded its execution deadline') from error
    if not ok:
        raise value
    return value


class TimedQdrant:
    """Per-operation timeout without mutating the client shared with Variant A."""
    def __init__(self, client, timeout):
        self.client, self.deadline = client, time.perf_counter() + timeout

    def query_points_groups(self, **kwargs):
        remaining = self.deadline - time.perf_counter()
        if remaining <= 0:
            raise LLMTimeout('retrieval deadline reached before Qdrant call')
        return self.client.query_points_groups(**kwargs, timeout=max(1, math.ceil(remaining)))


class AgentLLM:
    """Variant A's Ollama settings, with an action schema and a per-call timeout. Never retries."""

    def __init__(self, config):
        self.config = config

    def chat(self, messages, schema, timeout, max_output_tokens=None):
        c = self.config
        return OllamaClient({**c, 'timeout_seconds': timeout}).request('/api/chat', {
            'model': c['model'], 'messages': messages, 'stream': False, 'format': schema,
            'keep_alive': c['keep_alive'],
            'options': {'temperature': c['temperature'], 'seed': c['seed'],
                        'num_ctx': c['context_window'],
                        'num_predict': min(c['max_output_tokens'], max_output_tokens or c['max_output_tokens'])}})


def parse_action(raw, allowed):
    """The model only selects from this allowlist; nothing it writes is ever executed."""
    try:
        value = json.loads(raw)
    except (TypeError, ValueError) as error:
        raise ActionError('malformed_json') from error
    if not isinstance(value, dict) or not isinstance(value.get('action'), str):
        raise ActionError('schema_mismatch')
    if value['action'] not in ACTIONS:
        raise ActionError('unauthorized_action')
    if set(value) != ACTIONS[value['action']]:
        raise ActionError('schema_mismatch')
    if value['action'] not in allowed:
        raise ActionError('action_not_allowed_now')
    return value


def query_key(query):
    return ' '.join(re.findall(r'\w+', query.casefold()))


class SearchTool:
    """Read-only access to the shared global retriever, with Variant A's top-K."""

    def __init__(self, retriever, top_k, max_characters):
        self.retriever, self.top_k, self.max_characters = retriever, top_k, max_characters

    def validate(self, query):
        if not isinstance(query, str) or not query_key(query):
            raise ActionError('empty_or_malformed_query')
        if len(query) > self.max_characters:
            raise ActionError('query_too_long')

    def __call__(self, query, timeout=None):
        self.validate(query)
        start = time.perf_counter()
        status, results, error = 'ok', [], None
        try:
            retriever = self.retriever
            if timeout is not None and hasattr(retriever, 'client'):
                # The existing retriever only mutates last_latency_ms; isolate that field.
                retriever = copy.copy(retriever)
                retriever.client = TimedQdrant(retriever.client, timeout)
            operation = lambda: retriever.search(query, self.top_k)
            results = operation() if timeout is None else bounded_call(operation, timeout)
            status = 'ok' if results else 'empty'
        except LLMTimeout as failure:
            status, error = 'timeout', str(failure)
        except Exception as failure:
            status, error = 'error', f'{type(failure).__name__}: {failure}'
        if timeout is not None and time.perf_counter() - start >= timeout:
            status, results, error = 'timeout', [], 'retrieval execution deadline reached'
        return {'status': status, 'results': results, 'error': error,
                'latency_ms': (time.perf_counter() - start) * 1000}


class EvidenceStore:
    """Evidence for one request: one citation ID per document, every distinct chunk preserved."""

    def __init__(self):
        self.citations, self.chunks = {}, {}

    def add(self, results, search_number):
        new = 0
        for result in results:
            identifier = result['document_id']
            if identifier not in self.citations:
                self.citations[identifier] = f'D{len(self.citations) + 1}'
                new += 1
            key = result['metadata']['chunk_id']
            found = {'search': search_number, 'rank': result['rank']}
            if key in self.chunks:
                self.chunks[key]['found_by'].append(found)
                continue
            prefix = ' | '.join(result['titles']) + '\n'
            text = result['text']
            self.chunks[key] = {'chunk_id': key, 'document_id': identifier,
                                'citation_id': self.citations[identifier], 'title': result['title'],
                                'text': text[len(prefix):] if text.startswith(prefix) else text,
                                'sentence_indices': result['metadata']['sentence_indices'], 'found_by': [found]}
        return new

    def ordered(self):
        """Best rank first, then earliest search: each search's top results outrank any search's tail."""
        def key(chunk):
            return min((f['rank'], f['search']) for f in chunk['found_by']) + (chunk['chunk_id'],)
        return sorted(self.chunks.values(), key=key)


def render(prompt, chunks, observations, budget, allowed, question):
    values = {
        'evidence': '\n'.join(json.dumps({'id': c['citation_id'], 'title': c['title'], 'text': c['text']},
                                         ensure_ascii=False) for c in chunks) or '(none yet)',
        'observations': '\n'.join(json.dumps(o, ensure_ascii=False) for o in observations) or '(none)',
        'budget': budget, 'allowed': ', '.join(allowed), 'question': question}
    # One pass, so placeholder text inside untrusted data is never expanded.
    user = re.sub(r'\{(' + '|'.join(values) + r')\}', lambda m: values[m.group(1)], prompt['user'])
    return [{'role': 'system', 'content': prompt['system']}, {'role': 'user', 'content': user}]


class AgenticRAG:
    def __init__(self, retriever, llm, prompt, config, shared, count_tokens, top_k=8):
        self.llm, self.prompt, self.limits, self.shared = llm, prompt, config['limits'], shared
        if self.limits['max_llm_calls'] < 2 or self.limits['max_search_calls'] < 1:
            raise ValueError('The agent needs at least one search and two LLM calls')
        self.count_tokens = count_tokens
        self.tool = SearchTool(retriever, top_k, self.limits['max_query_characters'])

    def build_context(self, store, token_limit, *parts):
        """Same window, output reserve and evidence budget as Variant A, capped by the request budget."""
        context, llm = self.shared['context'], self.shared['llm']

        def size(chunks):
            return (sum(self.count_tokens(m['content']) for m in render(self.prompt, chunks, *parts))
                    + context['template_overhead_tokens'])

        used = size([])
        limit = min(llm['context_window'] - llm['max_output_tokens'],
                    used + context['evidence_token_budget'], token_limit)
        if used > limit:
            raise ContextError('Instructions and question exceed the remaining token limit')
        visible, excluded = [], []
        for chunk in store.ordered():
            total = size(visible + [chunk])
            if total > limit:
                excluded.append(chunk)
            else:
                visible.append(chunk)
                used = total
        return render(self.prompt, visible, *parts), visible, excluded, used

    def answer(self, question, question_id=None):
        start = time.perf_counter()
        limits, reserve = self.limits, self.shared['llm']['max_output_tokens']
        deadline = start + limits['total_timeout_seconds']
        # All request state is local, so nothing can leak between questions.
        store, observations, queries, steps = EvidenceStore(), [], [], []
        spent, final_only, failed_searches = 0, False, 0
        r = {'question': question, 'status': None, 'error': None, 'answer': '', 'citations': [],
             'cited_document_ids': [], 'raw_output': None, 'retrieved_document_ids': [],
             'supplied_documents': [], 'excluded_documents': [], 'prompt_version': self.prompt['version'],
             'retrieval_latency_ms': 0.0, 'generation_latency_ms': 0.0, 'input_tokens': None,
             'output_tokens': None, 'total_tokens': None, 'token_source': None, 'estimated_input_tokens': 0,
             'retrieval_calls': 0, 'llm_calls': 0, 'variant': 'B_agentic_rag', 'question_id': question_id,
             'trajectory_id': str(uuid.uuid4()), 'repeated_queries': 0, 'invalid_actions': 0,
             'budget_violations': [], 'charged_tokens': 0}

        def finish(status, reason, error=None):
            if status in ('answered', 'refused') and time.perf_counter() >= deadline:
                status, reason, error = 'timeout', 'total_timeout', 'final answer arrived after deadline'
            if status not in ('answered', 'refused'):
                r.update(answer='', citations=[], cited_document_ids=[])
            r.update(status=status, termination_reason=reason, error=error, agent_steps=len(steps),
                     unique_queries=list(queries), unique_retrieved_documents=len(store.citations),
                     retrieved_document_ids=list(store.citations),
                     search_limit_reached=r['retrieval_calls'] >= limits['max_search_calls'],
                     llm_limit_reached=r['llm_calls'] >= limits['max_llm_calls'],
                     charged_tokens=spent, token_limit_reached=spent >= limits['cumulative_token_budget'],
                     time_limit_reached=time.perf_counter() >= deadline,
                     trajectory=steps, end_to_end_latency_ms=(time.perf_counter() - start) * 1000)
            return r

        def describe(chunks):
            return [{k: c[k] for k in ('citation_id', 'document_id', 'title', 'chunk_id', 'sentence_indices')}
                    | {'found_by': [dict(f) for f in c['found_by']]} for c in chunks]

        def reject(step, reason):
            r['invalid_actions'] += 1
            r['error'] = reason
            step.update(action_status='rejected', action_error=reason)
            observations.append({'step': step['step'], 'result': 'rejected', 'reason': reason})

        if not isinstance(question, str) or not question.strip():
            return finish('invalid_request', 'invalid_request', 'question must be a nonempty string')

        while r['llm_calls'] < limits['max_llm_calls']:
            remaining_time = deadline - time.perf_counter()
            if remaining_time <= 0:
                return finish('timeout', 'total_timeout')
            calls_left = limits['max_llm_calls'] - r['llm_calls']
            searches_left = limits['max_search_calls'] - r['retrieval_calls']
            tokens_left = limits['cumulative_token_budget'] - spent

            def plan(allowed):
                budget = (f'{searches_left if "search" in allowed else 0} searches, {calls_left} actions, '
                          f'{tokens_left} tokens, {max(0, int(deadline - time.perf_counter()))} seconds')
                return self.build_context(store, tokens_left - reserve, observations, budget, allowed, question)

            allowed = ['final_answer']
            if not final_only and searches_left > 0 and calls_left > 1:
                allowed = ['search', 'final_answer'] if store.chunks else ['search']
            try:
                messages, visible, excluded, estimate = plan(allowed)
                # A search must leave room for a final call of the current size plus a full evidence budget.
                final_cost = min(estimate + self.shared['context']['evidence_token_budget'],
                                 self.shared['llm']['context_window'] - reserve) + reserve
                if 'search' in allowed and store.chunks and tokens_left - estimate - reserve < final_cost:
                    allowed = ['final_answer']
                    messages, visible, excluded, estimate = plan(allowed)
                if not store.chunks and tokens_left < 2 * (estimate + reserve):
                    raise ContextError('Insufficient tokens reserved for initial search and final generation')
            except ContextError as error:
                return finish('context_error', 'token_budget', str(error))
            if 'search' not in allowed and not store.chunks:
                return finish('retrieval_error' if failed_searches else 'invalid_output',
                              'no_successful_retrieval', r['error'] or 'no evidence retrieved')
            if 'search' not in allowed and not visible:
                return finish('context_error', 'token_budget', 'No evidence fits the remaining token budget')
            remaining_time = deadline - time.perf_counter()
            if remaining_time <= 0:
                return finish('timeout', 'total_timeout')
            output_capacity = min(reserve, tokens_left - estimate)
            if output_capacity <= 0:
                return finish('context_error', 'token_budget', 'No generation capacity remains')

            step = {'trajectory_id': r['trajectory_id'], 'question_id': question_id, 'variant': r['variant'],
                    'step': len(steps) + 1, 'allowed_actions': allowed, 'action': None, 'query': None,
                    'action_status': None, 'action_error': None, 'tool': None,
                    'visible_evidence': describe(visible), 'estimated_input_tokens': estimate,
                    'input_tokens': None, 'output_tokens': None, 'output_token_limit': output_capacity,
                    'remaining_seconds': remaining_time, 'remaining_tokens': tokens_left}
            steps.append(step)
            r['llm_calls'] += 1
            r['estimated_input_tokens'] += estimate
            r['supplied_documents'] = describe(visible)
            r['excluded_documents'] = [{'citation_id': c['citation_id'], 'document_id': c['document_id'],
                                        'chunk_id': c['chunk_id'], 'reason': 'token_budget'} for c in excluded]
            schemas = [SEARCH_SCHEMA] * ('search' in allowed) + [FINAL_SCHEMA] * ('final_answer' in allowed)
            response, failure = None, None
            mark = time.perf_counter()
            try:
                call_timeout = min(limits['llm_call_timeout_seconds'], deadline - time.perf_counter())
                schema = schemas[0] if len(schemas) == 1 else {'anyOf': schemas}
                payload = copy.deepcopy(messages)
                response = bounded_call(lambda: self.llm.chat(payload, schema, call_timeout,
                                                               max_output_tokens=output_capacity), call_timeout)
            except Exception as error:
                failure = error
            step['llm_latency_ms'] = (time.perf_counter() - mark) * 1000
            r['generation_latency_ms'] += step['llm_latency_ms']
            if failure is None and not (isinstance(response, dict) and isinstance(response.get('message'), dict)):
                failure = LLMError('unexpected Ollama response')
            if failure is not None:
                counts = ((response.get('prompt_eval_count'), response.get('eval_count'))
                          if isinstance(response, dict) else (None, None))
                if all(type(c) is int and c >= 0 for c in counts):
                    step.update(input_tokens=counts[0], output_tokens=counts[1])
                    for key, value in zip(('input_tokens', 'output_tokens', 'total_tokens'), (*counts, sum(counts))):
                        r[key] = (r[key] or 0) + value
                    spent += sum(counts)
                else:
                    # No trustworthy count on a failed call: charge its full reserved capacity.
                    spent += estimate + output_capacity
                step.update(action_status='llm_failure', action_error=str(failure), cumulative_tokens=spent)
                r['token_source'] = 'partial'
                if spent > limits['cumulative_token_budget']:
                    r['budget_violations'].append('cumulative_token_budget')
                    return finish('context_error', 'token_budget', 'actual model tokens exceeded cumulative budget')
                if isinstance(failure, LLMTimeout):
                    return finish('timeout', 'total_timeout' if time.perf_counter() >= deadline else 'llm_timeout', str(failure))
                return finish('llm_error', 'llm_error', str(failure))
            counts = response.get('prompt_eval_count'), response.get('eval_count')
            if all(type(c) is int and c >= 0 for c in counts):
                step.update(input_tokens=counts[0], output_tokens=counts[1])
                for key, value in zip(('input_tokens', 'output_tokens', 'total_tokens'), (*counts, sum(counts))):
                    r[key] = (r[key] or 0) + value
                r['token_source'] = r['token_source'] or 'ollama'
                spent += sum(counts)
            else:
                # Missing counts are charged at the worst case, so they cannot bypass the budget.
                r['token_source'] = 'partial'
                spent += estimate + output_capacity
            step['cumulative_tokens'] = spent
            if spent > limits['cumulative_token_budget']:
                r['budget_violations'].append('cumulative_token_budget')
                step['action_status'] = 'token_budget_exceeded'
                return finish('context_error', 'token_budget', 'actual model tokens exceeded cumulative budget')
            if time.perf_counter() >= deadline:
                step['action_status'] = 'deadline_exceeded'
                return finish('timeout', 'total_timeout', 'LLM response arrived after deadline')
            if step['output_tokens'] is not None and step['output_tokens'] > output_capacity:
                r['budget_violations'].append('output_token_limit')
                step['action_status'] = 'output_budget_exceeded'
                return finish('invalid_output', 'output_token_budget', 'model exceeded generation capacity')
            if (step['input_tokens'] or 0) > self.shared['llm']['context_window'] - reserve:
                step['action_status'] = 'context_overflow'
                return finish('context_error', 'context_overflow', 'reported prompt tokens exceed the input limit')

            r['raw_output'] = step['raw_output'] = response['message'].get('content')
            try:
                if response.get('done_reason') == 'length':
                    raise ActionError('output_token_limit')
                action = parse_action(r['raw_output'], allowed)
                step['action'] = action['action']
                if action['action'] == 'search':
                    step['query'] = action['query']
                    self.tool.validate(action['query'])
            except ActionError as error:
                reject(step, str(error))
                continue

            if action['action'] == 'search':
                if query_key(action['query']) in map(query_key, queries):
                    r['repeated_queries'] += 1
                    # A repeat means the agent is looping: finish from what it already has.
                    final_only = bool(store.chunks)
                    reject(step, 'repeated_query')
                    continue
                queries.append(action['query'])
                remaining_time = deadline - time.perf_counter()
                if remaining_time <= 0:
                    return finish('timeout', 'total_timeout')
                r['retrieval_calls'] += 1
                outcome = self.tool(action['query'], min(limits.get('search_call_timeout_seconds',
                                                        limits['llm_call_timeout_seconds']), remaining_time))
                r['retrieval_latency_ms'] += outcome['latency_ms']
                # Only the controller owns evidence. Late worker results are never committed.
                if outcome['status'] == 'timeout' or time.perf_counter() >= deadline:
                    step.update(action_status='tool_timeout', tool={
                        'name': 'search', 'status': 'timeout', 'error': outcome['error'],
                        'latency_ms': outcome['latency_ms'], 'new_documents': 0, 'results': []})
                    return finish('timeout', 'total_timeout' if time.perf_counter() >= deadline else 'search_timeout',
                                  outcome['error'])
                new = store.add(outcome['results'], r['retrieval_calls'])
                failed_searches += outcome['status'] != 'ok'
                step.update(action_status='executed', tool={
                    'name': 'search', 'status': outcome['status'], 'error': outcome['error'],
                    'latency_ms': outcome['latency_ms'], 'new_documents': new,
                    'results': [{'document_id': d['document_id'], 'rank': d['rank'],
                                 'chunk_id': d['metadata']['chunk_id']} for d in outcome['results']]})
                observations.append({'step': step['step'], 'query': action['query'], 'result': outcome['status'],
                                     'new_documents': new})
                continue

            answer, citations = action['answer'], action['citations']
            refused = answer == '' and citations == []
            by_citation = {c['citation_id']: c['document_id'] for c in visible}
            try:
                # Variant A's validator, so both variants accept exactly the same final answers.
                status, r['answer'], r['citations'] = validate_output(json.dumps({
                    'status': 'insufficient_evidence' if refused else 'answered',
                    'answer': answer, 'citations': citations}), by_citation)
            except OutputError as error:
                reject(step, str(error))
                continue
            step['action_status'] = 'accepted'
            r['cited_document_ids'] = [by_citation[c] for c in r['citations']]
            return finish(status, 'final_answer' if status == 'answered' else 'insufficient_evidence')
        return finish('invalid_output', 'llm_call_limit', r['error'])
