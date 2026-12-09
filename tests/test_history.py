import sqlite3

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from claimguard import intake, service
from claimguard.records import RecordStore, filter_claims
from claimguard.schemas import ClaimFilters, NewClaim
from tests.fakes import ESCALATE, FakeLLM, make_deps, new_claim, reply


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


def test_backfill_restores_a_new_claim_after_a_reset(
    form_options, passages, similar_claims, tmp_path, monkeypatch
):
    monkeypatch.setattr(intake, "form_options", lambda: form_options)
    saver = InMemorySaver()
    store_a = RecordStore(tmp_path / "a.sqlite")
    deps = make_deps(passages, similar_claims, FakeLLM(reply(85, "ESCALATE_SIU")))
    service.submit_claim(NewClaim.model_validate(new_claim()), store_a, saver, deps)
    store_b = RecordStore(tmp_path / "b.sqlite")
    service.backfill_records(store_b, saver, deps)
    restored, original = store_b.get_claim("N0001"), store_a.get_claim("N0001")
    assert restored is not None and original is not None
    assert restored.facts == original.facts
    assert restored.policy_state == original.policy_state
    assert store_b.add_claim(original.policy_state, original.facts).claim_id == "N0002"


def test_load_claim_finds_a_new_claim(tmp_path, facts):
    store = RecordStore(tmp_path / "r.sqlite")
    store.add_claim("OH", facts)
    assert service.load_claim("N0001", store) == (facts, "OH")
    with pytest.raises(service.ClaimNotFound):
        service.load_claim("N0002", store)


@pytest.fixture
def history(tmp_path, make_run, facts):
    store = RecordStore(tmp_path / "h.sqlite")
    store.save_run(
        make_run(
            thread_id="c0123-old",
            status="decided",
            triage_outcome="APPROVE",
            resolution="APPROVE",
            created_at="2026-12-08T09:00:00+00:00",
            updated_at="2026-12-08T09:00:00+00:00",
        )
    )
    store.save_run(
        make_run(
            thread_id="c0123-new",
            created_at="2026-12-10T09:00:00+00:00",
            updated_at="2026-12-10T09:00:00+00:00",
        )
    )
    store.save_run(
        make_run(
            thread_id="c0456",
            claim_id="C0456",
            incident_severity="Minor Damage",
            policy_state="OH",
            status="decided",
            resolution="ESCALATE_SIU",
            review_decision="ESCALATE_SIU",
            review_note="Photos contradict.",
            reviewed_at="2026-12-09T11:00:00+00:00",
            created_at="2026-12-09T10:00:00+00:00",
            updated_at="2026-12-09T11:00:00+00:00",
        )
    )
    store.save_run(
        make_run(
            thread_id="c0700",
            claim_id="C0700",
            status="decided",
            triage_outcome="ESCALATE_SIU",
            resolution="ESCALATE_SIU",
            created_at="2026-12-09T09:00:00+00:00",
            updated_at="2026-12-09T09:00:00+00:00",
        )
    )
    store.add_claim("IN", facts)
    with sqlite3.connect(store.path) as conn:
        conn.execute("UPDATE claims SET submitted_at = '2026-12-09T12:00:00+00:00'")
    return store


def test_one_summary_per_claim(history):
    by_id = {s.claim_id: s for s in history.claim_summaries()}
    assert by_id["C0123"].status == "pending" and by_id["C0123"].latest_run.thread_id == "c0123-new"
    assert by_id["C0123"].received_at == "2026-12-08T09:00:00+00:00"
    assert (by_id["N0001"].status, by_id["N0001"].source, by_id["N0001"].incident_severity) == (
        "received",
        "new",
        "Major Damage",
    )
    assert [s.claim_id for s in history.claim_summaries()] == [
        "C0123",
        "N0001",
        "C0456",
        "C0700",
    ]


@pytest.mark.parametrize(
    ("filters", "ids"),
    [
        ({"status": "pending"}, {"C0123"}),
        ({"status": "received"}, {"N0001"}),
        ({"resolution": "ESCALATE_SIU"}, {"C0456", "C0700"}),
        ({"decided_by": "adjuster"}, {"C0456"}),
        ({"decided_by": "agent", "status": "decided"}, {"C0700"}),
        ({"severity": "Minor Damage"}, {"C0456"}),
        ({"state": "OH"}, {"C0456"}),
        ({"source": "new"}, {"N0001"}),
        ({"q": "c04"}, {"C0456"}),
        (
            {"received_from": "2026-12-09", "received_to": "2026-12-09"},
            {"C0456", "C0700", "N0001"},
        ),
        ({"status": "", "severity": "", "q": ""}, {"C0123", "C0456", "C0700", "N0001"}),
    ],
)
def test_each_filter_narrows_the_list(history, filters, ids):
    claims = filter_claims(history.claim_summaries(), ClaimFilters.model_validate(filters))
    assert {c.claim_id for c in claims} == ids


def test_counts_ignore_the_filters(history):
    listed = service.list_claims(ClaimFilters(status="pending"), history)
    assert listed.counts == {"received": 1, "pending": 1, "decided": 2}
    assert len(listed.claims) == 1


def test_the_record_rebuilds_the_review_payload(claims, deps, tmp_path):
    store, saver = RecordStore(tmp_path / "r.sqlite"), InMemorySaver()
    service.triage("C0123", "agent", saver, deps, store)
    record = service.claim_record("C0123", store, saver, deps)
    assert record.latest is not None and record.review_payload is not None
    assert record.latest.pending_review and len(record.runs) == 1
    assert list(record.review_payload) == ["claim_id", "summary", "evidence", "assessment"]


def test_a_record_survives_a_lost_checkpoint(claims, deps, tmp_path, make_run):
    store = RecordStore(tmp_path / "r.sqlite")
    store.save_run(make_run(thread_id="gone"))
    record = service.claim_record("C0123", store, InMemorySaver(), deps)
    assert (record.latest, record.review_payload, len(record.runs)) == (None, None, 1)


def test_an_unknown_claim_has_no_record(deps, tmp_path):
    with pytest.raises(service.ClaimNotFound):
        service.claim_record("N0042", RecordStore(tmp_path / "r.sqlite"), InMemorySaver(), deps)
