import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from claimguard.records import RecordStore, RecordStoreMismatch, source_of


def test_add_claim_assigns_sequential_ids(tmp_path, facts):
    store = RecordStore(tmp_path / "r.sqlite")
    first = store.add_claim("IN", facts)
    second = store.add_claim("OH", facts)
    assert (first.claim_id, second.claim_id) == ("N0001", "N0002")
    assert store.get_claim("N0001") == first
    assert first.facts == facts
    assert store.get_claim("N9999") is None


def test_claims_filed_at_once_get_distinct_ids(tmp_path, facts):
    store = RecordStore(tmp_path / "r.sqlite")
    with ThreadPoolExecutor(8) as pool:
        ids = list(pool.map(lambda _: store.add_claim("IN", facts).claim_id, range(8)))
    assert sorted(ids) == [f"N{i:04d}" for i in range(1, 9)]


def test_save_run_replaces_by_thread_id(tmp_path, make_run):
    store = RecordStore(tmp_path / "r.sqlite")
    store.save_run(make_run())
    decided = make_run(
        status="decided",
        resolution="APPROVE",
        review_decision="APPROVE",
        review_note="Checked.",
        reviewed_at="2026-12-09T11:00:00+00:00",
        updated_at="2026-12-09T11:00:00+00:00",
    )
    store.save_run(decided)
    assert store.runs_for("C0123") == [decided]


def test_runs_for_lists_newest_first(tmp_path, make_run):
    store = RecordStore(tmp_path / "r.sqlite")
    old = make_run(thread_id="t1", created_at="2026-12-08T09:00:00+00:00")
    new = make_run(thread_id="t2", created_at="2026-12-09T09:00:00+00:00")
    store.save_run(old)
    store.save_run(new)
    assert [r.thread_id for r in store.runs_for("C0123")] == ["t2", "t1"]


def test_a_different_schema_version_raises(tmp_path):
    path = tmp_path / "r.sqlite"
    RecordStore(path)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("UPDATE meta SET value = '0' WHERE key = 'schema_version'")
    with pytest.raises(RecordStoreMismatch, match="schema version 0"):
        RecordStore(path)


def test_add_claim_skips_an_id_present_only_in_runs(tmp_path, facts, make_run):
    store = RecordStore(tmp_path / "r.sqlite")
    store.save_run(make_run(thread_id="t-n", claim_id="N0003", source="new"))
    assert store.add_claim("IN", facts).claim_id == "N0004"


def test_source_of():
    assert (source_of("N0001"), source_of("C0001")) == ("new", "dataset")


def test_the_claim_list_breaks_ties_by_claim_id(tmp_path, facts):
    store = RecordStore(tmp_path / "r.sqlite")
    for _ in range(6):
        store.add_claim("IN", facts)
    with closing(sqlite3.connect(store.path)) as conn, conn:
        conn.execute("UPDATE claims SET submitted_at = '2026-12-09T12:00:00+00:00'")
    expected = [f"N{i:04d}" for i in range(6, 0, -1)]
    for _ in range(3):
        assert [s.claim_id for s in store.claim_summaries()] == expected
