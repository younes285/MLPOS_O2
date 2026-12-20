"""Regression specifications for the three defects identified in the Phase 4 audit."""
from types import SimpleNamespace
import threading
import time

import pytest

import rag_data.agentic as controller
from test_agentic import LLM, QUESTION, Retriever, agent, final, search


def test_retrieval_cannot_overrun_total_request_deadline(monkeypatch):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(controller, 'time', SimpleNamespace(perf_counter=lambda: clock.now))

    class SlowRetriever(Retriever):
        def search(self, query, top_k):
            clock.now += 10
            return super().search(query, top_k)

    result = agent(LLM(search('a'), final()), SlowRetriever(), total_timeout_seconds=1).answer(QUESTION)
    assert result['status'] == 'timeout'
    assert result['retrieved_document_ids'] == []


def test_late_final_answer_is_not_accepted(monkeypatch):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(controller, 'time', SimpleNamespace(perf_counter=lambda: clock.now))

    class LateFinal(LLM):
        def chat(self, messages, schema, timeout, max_output_tokens=None):
            response = super().chat(messages, schema, timeout, max_output_tokens)
            if len(self.calls) == 2:
                clock.now += 2
            return response

    result = agent(LateFinal(search('a'), final()), total_timeout_seconds=1).answer(QUESTION)
    assert result['status'] == 'timeout'


def test_reported_token_budget_overrun_cannot_return_success():
    result = agent(LLM(search('a'), final(), tokens=(1000, 10)),
                   cumulative_token_budget=1800).answer(QUESTION)
    assert result['total_tokens'] > 1800  # Reproduce an underestimated prompt, still inside the model window.
    assert result['status'] != 'answered'
    assert result['termination_reason'] == 'token_budget'


@pytest.mark.parametrize('operation', ['retrieval', 'llm'])
def test_blocked_operation_returns_on_deadline_and_cannot_change_finished_state(operation):
    released, finished = threading.Event(), threading.Event()

    class BlockedRetriever(Retriever):
        def search(self, query, top_k):
            released.wait(2)
            try:
                return super().search(query, top_k)
            finally:
                finished.set()

    class BlockedLLM(LLM):
        def chat(self, *args, **kwargs):
            released.wait(2)
            try:
                return super().chat(*args, **kwargs)
            finally:
                finished.set()

    llm = BlockedLLM(search('a')) if operation == 'llm' else LLM(search('a'), final())
    retriever = BlockedRetriever() if operation == 'retrieval' else Retriever()
    started = time.perf_counter()
    r = agent(llm, retriever, total_timeout_seconds=0.08).answer(QUESTION)
    elapsed = time.perf_counter() - started
    assert r['status'] == 'timeout' and elapsed < 0.8
    assert r['retrieved_document_ids'] == [] and r['answer'] == ''
    import copy
    frozen = copy.deepcopy(r)
    released.set()
    assert finished.wait(1)
    assert r == frozen  # A late worker has no references to the finished request/evidence.


def test_malformed_response_still_charges_reported_tokens():
    class BadEnvelope(LLM):
        def chat(self, *args, **kwargs):
            return {'message': None, 'prompt_eval_count': 25000, 'eval_count': 10}

    r = agent(BadEnvelope(search('a'))).answer(QUESTION)
    assert r['termination_reason'] == 'token_budget' and r['total_tokens'] == 25010
    assert r['llm_calls'] == 1 and r['retrieval_calls'] == 0


def test_query_client_timeout_is_forwarded_without_mutating_shared_retriever():
    from rag_data.agentic import SearchTool

    class Client:
        def query_points_groups(self, **kwargs):
            return kwargs

    class TimedRetriever:
        client = Client()
        last_latency_ms = None

        def search(self, query, top_k):
            value = self.client.query_points_groups(query=query)['timeout']
            self.last_latency_ms = value
            return []

    shared = TimedRetriever()
    outcome = SearchTool(shared, 8, 300)('a', timeout=0.5)
    assert outcome['status'] == 'empty' and shared.last_latency_ms is None


def test_budget_and_output_cap_are_supplied_before_each_call():
    class Capped(LLM):
        def chat(self, messages, schema, timeout, max_output_tokens=None):
            assert max_output_tokens == 10 and timeout > 0
            assert 'tokens,' in messages[-1]['content'] and 'seconds' in messages[-1]['content']
            return super().chat(messages, schema, timeout, max_output_tokens)

    assert agent(Capped(search('a'), final())).answer(QUESTION)['status'] == 'answered'
