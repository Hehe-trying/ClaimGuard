import sqlite3

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import ValidationError

from claimguard import data, service, trace
from claimguard.graph import Deps
from claimguard.schemas import ReviewDecision
from tests.fakes import FakeLLM, reply

APPROVE = ReviewDecision(decision="APPROVE", note="Repair invoice checked; damage matches.")
ESCALATE = ReviewDecision(decision="ESCALATE_SIU", note="Photos contradict the reported impact.")


@pytest.fixture(autouse=True)
def trace_file(tmp_path, monkeypatch):
    path = tmp_path / "traces.jsonl"
    monkeypatch.setattr(trace, "TRACE_FILE", path)
    return path


@pytest.fixture
def claims(make_row, monkeypatch):
    rows = {
        "C0123": make_row(),
        "C0456": make_row(claim_id="C0456", incident_severity="Minor Damage"),
    }
    monkeypatch.setattr(
        service, "load_claim", lambda claim_id: (data.claim_facts(rows[claim_id]), "IN")
    )
    return rows


def make_deps(passages, similar_claims, fake: FakeLLM) -> Deps:
    return Deps(
        model_score=lambda facts: 50,
        retrieve=lambda facts, flags, state: passages,
        find_similar=lambda facts, claim_id: similar_claims,
        complete=fake,
        data_sha256="0" * 64,
    )


@pytest.fixture
def deps(passages, similar_claims):
    return make_deps(passages, similar_claims, FakeLLM(*[reply(55)] * 5))


def test_review_pauses_and_is_listed(claims, deps, trace_file) -> None:
    saver = InMemorySaver()
    run = service.triage("C0123", "agent", saver, deps)
    assert run.pending_review and run.resolution is None
    assert run.result.triage_outcome == "REVIEW"

    [pending] = service.list_pending_reviews(None, saver, deps)
    assert (pending.thread_id, pending.claim_id) == (run.thread_id, "C0123")
    assert list(pending.review_payload) == ["claim_id", "summary", "evidence", "assessment"]
    nodes = [line["node"] for line in trace.read_trace(run.result.run_id, trace_file)]
    assert nodes[-1] == "queue_review" and "human_review" not in nodes


def test_resume_approves_and_records_the_decision_once(claims, deps, trace_file) -> None:
    saver = InMemorySaver()
    run = service.triage("C0123", "agent", saver, deps)
    done = service.resume_review(run.thread_id, APPROVE, saver, deps)
    assert not done.pending_review and done.resolution == "APPROVE"
    assert done.review_decision == {**APPROVE.model_dump(), "agrees_with_assessment": None}
    assert done.referral_packet is None
    assert service.list_pending_reviews(None, saver, deps) == []
    nodes = [line["node"] for line in trace.read_trace(run.result.run_id, trace_file)]
    assert nodes.count("queue_review") == 1 and nodes.count("human_review") == 1


def test_an_escalation_gets_a_referral_packet_with_the_note(claims, deps) -> None:
    saver = InMemorySaver()
    run = service.triage("C0123", "agent", saver, deps)
    done = service.resume_review(run.thread_id, ESCALATE, saver, deps)
    assert done.resolution == "ESCALATE_SIU"
    assert done.result.triage_outcome == "REVIEW"
    packet = done.referral_packet or ""
    assert "Photos contradict the reported impact." in packet
    assert "## Similar past claims" in packet


def test_resume_guards(claims, deps) -> None:
    saver = InMemorySaver()
    with pytest.raises(service.ReviewNotFound):
        service.resume_review("no-such-thread", APPROVE, saver, deps)
    run = service.triage("C0123", "agent", saver, deps)
    service.resume_review(run.thread_id, APPROVE, saver, deps)
    with pytest.raises(service.ReviewConflict):
        service.resume_review(run.thread_id, ESCALATE, saver, deps)


def test_triage_is_idempotent_while_a_review_is_pending(claims, passages, similar_claims) -> None:
    fake = FakeLLM(*[reply(55)] * 3)
    deps = make_deps(passages, similar_claims, fake)
    saver = InMemorySaver()
    first = service.triage("C0123", "agent", saver, deps)
    again = service.triage("C0123", "agent", saver, deps)
    assert again.thread_id == first.thread_id and len(fake.messages) == 1

    service.resume_review(first.thread_id, APPROVE, saver, deps)
    fresh = service.triage("C0123", "agent", saver, deps)
    assert fresh.thread_id != first.thread_id and fresh.pending_review


def test_only_review_pauses(claims, passages, similar_claims) -> None:
    saver = InMemorySaver()
    approve = make_deps(passages, similar_claims, FakeLLM(reply(10, "APPROVE")))
    escalate = make_deps(passages, similar_claims, FakeLLM(reply(85, "ESCALATE_SIU")))
    approve.model_score = escalate.model_score = lambda facts: 20
    assert service.triage("C0456", "agent", saver, approve).resolution == "APPROVE"
    run = service.triage("C0123", "agent", saver, escalate)
    assert (run.pending_review, run.resolution) == (False, "ESCALATE_SIU")
    assert service.list_pending_reviews(None, saver, approve) == []


def test_rules_mode_reviews_pause_too(claims, deps) -> None:
    saver = InMemorySaver()
    run = service.triage("C0123", "rules", saver, deps)
    assert run.pending_review and run.result.decided_by == "rules"


def test_a_decision_needs_a_note() -> None:
    with pytest.raises(ValidationError):
        ReviewDecision(decision="APPROVE", note="   ")
    with pytest.raises(ValidationError):
        ReviewDecision.model_validate({"decision": "DENY", "note": "no"})


def test_a_review_survives_a_new_connection(claims, deps, tmp_path) -> None:
    path = tmp_path / "checkpoints.sqlite"
    first = SqliteSaver(sqlite3.connect(path, check_same_thread=False))
    run = service.triage("C0123", "agent", first, deps)
    first.conn.close()

    second = SqliteSaver(sqlite3.connect(path, check_same_thread=False))
    [pending] = service.list_pending_reviews("C0123", second, deps)
    assert pending.thread_id == run.thread_id
    done = service.resume_review(run.thread_id, APPROVE, second, deps)
    assert done.resolution == "APPROVE" and done.result.run_id == run.result.run_id
