import asyncio
import json
import sys
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from mcp import Client, StdioServerParameters

from claimguard import data, graph, rag, service, similar, trace
from claimguard.graph import Deps
from mcp_server import server
from tests.fakes import FakeLLM, reply

SERVER = Path(__file__).resolve().parents[1] / "mcp_server" / "server.py"
TOOLS = {"search_policy", "find_similar_claims", "triage_claim", "list_pending_reviews"}


@pytest.fixture(autouse=True)
def fakes(make_row, passages, similar_claims, tmp_path, monkeypatch):
    monkeypatch.setattr(trace, "TRACE_FILE", tmp_path / "traces.jsonl")
    monkeypatch.setattr(rag, "state_documents", lambda: {"IN": "test-in-doc"})
    monkeypatch.setattr(rag, "retrieve", lambda query, state, k: passages[:k])
    monkeypatch.setattr(similar, "find_similar", lambda facts, claim_id: similar_claims)

    def load_claim(claim_id, records=None):
        if claim_id != "C0123":
            raise service.ClaimNotFound(f"no claim has id {claim_id!r}")
        return data.claim_facts(make_row()), "IN"

    monkeypatch.setattr(service, "load_claim", load_claim)
    saver = InMemorySaver()
    monkeypatch.setattr(service, "default_checkpointer", lambda: saver)
    fake_deps = Deps(
        model_score=lambda facts: 50,
        retrieve=lambda facts, flags, state: passages,
        find_similar=lambda facts, claim_id: similar_claims,
        complete=FakeLLM(*[reply(55)] * 3),
        data_sha256="0" * 64,
    )
    monkeypatch.setattr(graph, "Deps", lambda: fake_deps)


def run(coroutine_fn):
    async def with_client():
        async with Client(server.mcp, raise_exceptions=True) as client:
            return await coroutine_fn(client)

    return asyncio.run(with_client())


def test_the_four_tools_and_no_review_decision_tool() -> None:
    tools = run(lambda c: c.list_tools()).tools
    assert {t.name for t in tools} == TOOLS
    by_name = {t.name: t for t in tools}
    assert by_name["search_policy"].annotations.read_only_hint
    assert not by_name["triage_claim"].annotations
    assert "description" in by_name["search_policy"].input_schema["properties"]["query"]


def test_search_policy_returns_passages_and_traces_the_call(tmp_path) -> None:
    result = run(lambda c: c.call_tool("search_policy", {"query": "duties after a loss"}))
    assert not result.is_error
    ids = [p["id"] for p in result.structured_content["result"]]
    assert ids == ["test-in-doc:p004:k01", "test-iso-doc:p009:k02"]
    lines = [json.loads(line) for line in (tmp_path / "traces.jsonl").read_text().splitlines()]
    assert [line["node"] for line in lines] == ["mcp.search_policy"]


def test_bad_arguments_come_back_as_tool_errors() -> None:
    bad_state = run(lambda c: c.call_tool("search_policy", {"query": "x", "policy_state": "TX"}))
    assert bad_state.is_error and "policy_state must be one of" in bad_state.content[0].text
    unknown = run(lambda c: c.call_tool("find_similar_claims", {"claim_id": "C9999"}))
    assert unknown.is_error and "no claim has id 'C9999'" in unknown.content[0].text


def test_triage_pauses_and_the_review_is_listed_but_not_resolvable() -> None:
    async def triage_then_list(client):
        triaged = await client.call_tool("triage_claim", {"claim_id": "C0123"})
        pending = await client.call_tool("list_pending_reviews", {})
        return triaged, pending

    triaged, pending = run(triage_then_list)
    run_body = triaged.structured_content
    assert run_body["pending_review"] and run_body["result"]["triage_outcome"] == "REVIEW"
    [review] = pending.structured_content["result"]
    assert review["thread_id"] == run_body["thread_id"]


def test_starts_over_stdio_from_another_folder() -> None:
    async def list_tools():
        params = StdioServerParameters(command=sys.executable, args=[str(SERVER)], cwd="/")
        async with Client(params) as client:
            return {t.name for t in (await client.list_tools()).tools}

    assert asyncio.run(list_tools()) == TOOLS
