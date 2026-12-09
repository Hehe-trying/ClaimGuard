import uuid

import httpx2
import openai
import pytest
from langgraph.checkpoint.memory import InMemorySaver

from claimguard import data, llm, service, trace
from claimguard.graph import MAX_RETRIES, Deps, build_graph

INVALID = "invalid"
API_ERROR = "api_error"
PASSAGE = "test-in-doc:p004:k01"


def reply(score: int, outcome: str = "REVIEW", cited: list[str] | None = None) -> dict:
    return {
        "proposed_outcome": outcome,
        "fraud_score": score,
        "reasons": ["Major damage on a large claim."],
        "cited_passage_ids": [PASSAGE] if cited is None else cited,
        "coverage_notes": [],
    }


class FakeLLM:
    def __init__(self, *script: dict | str) -> None:
        self.script = list(script)
        self.messages: list[list[dict[str, str]]] = []

    def __call__(self, messages, schema):
        self.messages.append(messages)
        step = self.script.pop(0)
        usage = llm.Usage(input_tokens=1200, output_tokens=90)
        if step == INVALID:
            raise llm.InvalidReply("fraud_score: must be at most 100", "{}", usage, 800, "fake")
        if step == API_ERROR:
            raise openai.APIConnectionError(request=httpx2.Request("POST", "http://test"))
        return llm.Completion(schema.model_validate(step), usage, 800, False, "key", "fake")


@pytest.fixture(autouse=True)
def trace_file(tmp_path, monkeypatch):
    path = tmp_path / "traces.jsonl"
    monkeypatch.setattr(trace, "TRACE_FILE", path)
    return path


@pytest.fixture
def run(passages, similar_claims):
    def _run(row, mode="agent", model_score=60, fake=None):
        deps = Deps(
            model_score=lambda facts: model_score,
            retrieve=lambda facts, flags, state: passages,
            find_similar=lambda facts, claim_id: similar_claims,
            complete=fake or FakeLLM(),
            data_sha256="0" * 64,
        )
        graph = build_graph(InMemorySaver(), deps)
        state = graph.invoke(
            {
                "run_id": "run-test",
                "claim_id": row["claim_id"],
                "mode": mode,
                "policy_state": row["policy_state"],
                "facts": data.claim_facts(row).model_dump(mode="json"),
            },
            {"configurable": {"thread_id": str(uuid.uuid4())}},
        )
        return state["result"], state

    return _run


def trivial(make_row):
    return make_row(
        incident_severity="Trivial Damage",
        total_claim_amount=5000,
        injury_claim=0,
        property_claim=1000,
        vehicle_claim=4000,
    )


def test_a_valid_reply_goes_through_every_node(run, make_row, trace_file) -> None:
    fake = FakeLLM(reply(55))
    result, _ = run(make_row(), fake=fake)
    assert (result["triage_outcome"], result["decided_by"]) == ("REVIEW", "agent")
    assert (result["fraud_score"], result["llm_score"]) == (55, 55)
    assert result["cited_passage_ids"] == [PASSAGE] and len(fake.messages) == 1
    nodes = [line["node"] for line in trace.read_trace("run-test", trace_file)]
    assert nodes == ["red_flags", "retrieve_policy", "similar_claims", "assess", "guardrails"]


def test_an_invalid_reply_is_retried_with_the_error(run, make_row) -> None:
    fake = FakeLLM(INVALID, reply(40))
    result, state = run(make_row(), fake=fake)
    assert result["decided_by"] == "agent" and state["attempts"] == 2
    assert "must be at most 100" in fake.messages[1][1]["content"]
    assert [c["error"] is None for c in state["llm_calls"]] == [False, True]


def test_an_api_error_counts_as_a_failed_attempt(run, make_row) -> None:
    result, state = run(make_row(), fake=FakeLLM(API_ERROR, reply(40)))
    assert result["decided_by"] == "agent" and len(state["llm_calls"]) == 2
    assert state["llm_calls"][0]["error"].startswith("APIConnectionError")


def test_always_invalid_falls_back_to_review(run, make_row) -> None:
    fake = FakeLLM(*[INVALID] * (MAX_RETRIES + 1))
    result, _ = run(make_row(), model_score=10, fake=fake)
    assert (result["triage_outcome"], result["decided_by"]) == ("REVIEW", "fallback")
    assert result["fallback"] and result["fraud_score"] is None
    assert len(fake.messages) == MAX_RETRIES + 1


def test_an_uncited_id_is_removed(run, make_row) -> None:
    result, _ = run(make_row(), fake=FakeLLM(reply(50, cited=[PASSAGE, "made-up:p001:k01"])))
    assert result["cited_passage_ids"] == [PASSAGE]
    assert result["dropped_citation_ids"] == ["made-up:p001:k01"]


def test_a_low_llm_score_is_clamped(run, make_row) -> None:
    result, _ = run(make_row(), model_score=60, fake=FakeLLM(reply(10, "APPROVE")))
    assert (result["fraud_score"], result["triage_outcome"]) == (45, "REVIEW")


def test_a_high_score_escalates_with_a_referral_packet(run, make_row) -> None:
    result, state = run(make_row(), fake=FakeLLM(reply(82, "ESCALATE_SIU")))
    assert result["triage_outcome"] == "ESCALATE_SIU"
    assert state["referral_packet"].startswith("# SIU referral: claim C0123")


@pytest.mark.parametrize("mode", ["rules", "model", "agent"])
def test_an_integrity_failure_goes_to_review_without_the_llm(run, make_row, mode) -> None:
    fake = FakeLLM()
    result, _ = run(make_row(incident_date="2009-01-01"), mode=mode, fake=fake)
    assert (result["triage_outcome"], result["decided_by"]) == ("REVIEW", "integrity_check")
    assert fake.messages == []


@pytest.mark.parametrize("mode", ["rules", "model", "agent"])
def test_a_fast_track_approves_without_the_llm(run, make_row, mode) -> None:
    fake = FakeLLM()
    result, _ = run(trivial(make_row), mode=mode, model_score=20, fake=fake)
    assert (result["triage_outcome"], result["decided_by"]) == ("APPROVE", "fast_track")
    assert fake.messages == []


def test_rules_mode(run, make_row) -> None:
    flagged, _ = run(make_row(), mode="rules")
    clean, _ = run(make_row(incident_severity="Minor Damage"), mode="rules", model_score=50)
    assert (flagged["triage_outcome"], clean["triage_outcome"]) == ("REVIEW", "APPROVE")
    assert flagged["decided_by"] == clean["decided_by"] == "rules"


@pytest.mark.parametrize(("score", "expected"), [(20, "APPROVE"), (50, "REVIEW"), (80, "REVIEW")])
def test_model_mode(run, make_row, score, expected) -> None:
    result, _ = run(make_row(), mode="model", model_score=score)
    assert (result["triage_outcome"], result["decided_by"]) == (expected, "model")


@pytest.mark.parametrize("mode", ["rules", "model"])
def test_no_path_reaches_escalate_siu_without_the_llm(run, make_row, mode) -> None:
    for row in (make_row(), make_row(incident_severity="Minor Damage"), trivial(make_row)):
        result, _ = run(row, mode=mode, model_score=100)
        assert result["triage_outcome"] != "ESCALATE_SIU"
    fallback, _ = run(make_row(), model_score=100, fake=FakeLLM(*[INVALID] * 3))
    assert fallback["triage_outcome"] == "REVIEW"


def test_service_triage_returns_the_result_and_a_fresh_thread(make_row, monkeypatch) -> None:
    row = make_row()
    monkeypatch.setattr(service, "load_claim", lambda cid: (data.claim_facts(row), "IN"))
    deps = Deps(
        model_score=lambda facts: 30,
        retrieve=lambda *a: [],
        find_similar=lambda *a: [],
        complete=FakeLLM(reply(20, "APPROVE", cited=[]), reply(20, "APPROVE", cited=[])),
        data_sha256="0" * 64,
    )
    first = service.triage("C0123", "agent", deps=deps)
    second = service.triage("C0123", "agent", deps=deps)
    assert first.result.triage_outcome == "APPROVE" and first.thread_id != second.thread_id
    assert first.result.run_id != second.result.run_id
