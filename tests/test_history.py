import pytest
from langgraph.checkpoint.memory import InMemorySaver

from claimguard import service
from claimguard.records import RecordStore
from tests.fakes import ESCALATE, FakeLLM, make_deps, reply


def test_triage_writes_a_run(claims, passages, similar_claims, tmp_path):
    store, saver = RecordStore(tmp_path / "r.sqlite"), InMemorySaver()
    deps = make_deps(
        passages, similar_claims, FakeLLM(reply(12, "APPROVE", cited=[])), model_score=20
    )
    run = service.triage("C0456", "agent", saver, deps, store)
    [row] = store.runs_for("C0456")
    assert (row.thread_id, row.source, row.status, row.resolution) == (
        run.thread_id,
        "dataset",
        "decided",
        "APPROVE",
    )
    assert (row.incident_severity, row.policy_state) == ("Minor Damage", "IN")
    assert row.created_at <= row.updated_at


def test_triage_without_a_store_writes_nothing(claims, deps):
    service.triage("C0123", "agent", InMemorySaver(), deps)
    assert service.default_records().runs_for("C0123") == []


def test_resume_updates_the_same_row(claims, deps, tmp_path):
    store, saver = RecordStore(tmp_path / "r.sqlite"), InMemorySaver()
    run = service.triage("C0123", "agent", saver, deps, store)
    [paused] = store.runs_for("C0123")
    assert (paused.status, paused.resolution) == ("pending", None)
    assert service.triage("C0123", "agent", saver, deps, store).thread_id == run.thread_id
    service.resume_review(run.thread_id, ESCALATE, saver, deps, store)
    [done] = store.runs_for("C0123")
    assert (done.status, done.resolution, done.review_decision, done.review_note) == (
        "decided",
        "ESCALATE_SIU",
        "ESCALATE_SIU",
        ESCALATE.note,
    )
    assert done.created_at == paused.created_at and done.reviewed_at == done.updated_at


def test_backfill_copies_each_run_once(claims, passages, similar_claims, tmp_path):
    saver, store = InMemorySaver(), RecordStore(tmp_path / "r.sqlite")
    deps = make_deps(
        passages, similar_claims, FakeLLM(reply(55), reply(12, "APPROVE", cited=[])), model_score=20
    )
    service.triage("C0123", "agent", saver, deps)
    service.triage("C0456", "agent", saver, deps)
    assert service.backfill_records(store, saver, deps) == 2
    assert service.backfill_records(store, saver, deps) == 2
    assert len(store.runs_for("C0123")) == len(store.runs_for("C0456")) == 1


def test_load_claim_finds_a_new_claim(tmp_path, facts):
    store = RecordStore(tmp_path / "r.sqlite")
    store.add_claim("OH", facts)
    assert service.load_claim("N0001", store) == (facts, "OH")
    with pytest.raises(service.ClaimNotFound):
        service.load_claim("N0002", store)
