import functools
import logging
import sqlite3
import uuid
from typing import Any, cast

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, StateSnapshot

from claimguard import config, data, intake
from claimguard.evidence import review_payload
from claimguard.graph import ClaimState, Deps, build_graph, evidence_blocks
from claimguard.records import RecordStore, filter_claims, source_of
from claimguard.schemas import (
    ClaimFacts,
    ClaimFilters,
    ClaimList,
    ClaimRecord,
    ClaimStatusView,
    Mode,
    NewClaim,
    Outcome,
    PendingReview,
    PolicyholderStatus,
    ReviewDecision,
    RunRecord,
    StoredClaim,
    TriageResult,
    TriageRun,
)

log = logging.getLogger(__name__)


class ClaimNotFound(LookupError):
    pass


class ReviewNotFound(LookupError):
    pass


class ReviewConflict(RuntimeError):
    pass


@functools.cache
def default_checkpointer() -> SqliteSaver:
    config.CHECKPOINT_DB.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(config.CHECKPOINT_DB, check_same_thread=False))


def default_records() -> RecordStore:
    return RecordStore(config.RECORDS_DB)


def load_claim(claim_id: str, records: RecordStore | None = None) -> tuple[ClaimFacts, str]:
    if claim_id.startswith("N"):
        stored = (records or default_records()).get_claim(claim_id)
        if stored is None:
            raise ClaimNotFound(f"no claim has id {claim_id!r}")
        return stored.facts, stored.policy_state
    try:
        row, _split = data.find_claim(claim_id)
    except KeyError as error:
        raise ClaimNotFound(f"no claim has id {claim_id!r}") from error
    return data.claim_facts(row), str(row["policy_state"])


def _thread(thread_id: str) -> Any:
    return {"configurable": {"thread_id": thread_id}}


def _run_from_state(thread_id: str, snapshot: StateSnapshot) -> TriageRun:
    values = snapshot.values
    result = TriageResult.model_validate(values["result"])
    review = values.get("review_decision")
    pending = bool(snapshot.interrupts)
    resolution: Outcome | None
    if pending:
        resolution = None
    elif review:
        resolution = review["decision"]
    else:
        resolution = result.triage_outcome
    return TriageRun(
        thread_id=thread_id,
        result=result,
        pending_review=pending,
        resolution=resolution,
        review_decision=review,
        referral_packet=values.get("referral_packet"),
        llm_calls=values.get("llm_calls", []),
    )


def run_record(graph: CompiledStateGraph, thread_id: str) -> RunRecord | None:
    snapshots = list(graph.get_state_history(_thread(thread_id)))
    if not snapshots or "result" not in snapshots[0].values:
        return None
    latest, oldest = snapshots[0], snapshots[-1]
    values = latest.values
    result = TriageResult.model_validate(values["result"])
    review = values.get("review_decision")
    run = _run_from_state(thread_id, latest)
    updated_at = latest.created_at or ""
    return RunRecord(
        thread_id=thread_id,
        claim_id=result.claim_id,
        source=source_of(result.claim_id),
        mode=result.mode,
        incident_severity=values["facts"]["incident_severity"],
        policy_state=values["policy_state"],
        triage_outcome=result.triage_outcome,
        decided_by=result.decided_by,
        fraud_score=result.fraud_score,
        model_score=result.model_score,
        status="pending" if run.pending_review else "decided",
        resolution=run.resolution,
        review_decision=review["decision"] if review else None,
        review_note=review["note"] if review else None,
        reviewed_at=updated_at if review else None,
        created_at=oldest.created_at or updated_at,
        updated_at=updated_at,
    )


def _save_run(records: RecordStore, graph: CompiledStateGraph, thread_id: str) -> RunRecord | None:
    record = run_record(graph, thread_id)
    if record is not None:
        records.save_run(record)
    return record


def backfill_records(
    records: RecordStore,
    checkpointer: BaseCheckpointSaver | None = None,
    deps: Deps | None = None,
) -> int:
    checkpointer = checkpointer or default_checkpointer()
    graph = build_graph(checkpointer, deps)
    thread_ids = dict.fromkeys(
        saved.config["configurable"]["thread_id"] for saved in checkpointer.list(None)
    )
    saved_count = 0
    for thread_id in reversed(list(thread_ids)):
        record = _save_run(records, graph, thread_id)
        if record is None:
            continue
        saved_count += 1
        if record.source == "new":
            values = graph.get_state(_thread(thread_id)).values
            records.restore_claim(
                StoredClaim(
                    claim_id=record.claim_id,
                    policy_state=values["policy_state"],
                    facts=ClaimFacts.model_validate(values["facts"]),
                    submitted_at=record.created_at,
                )
            )
    return saved_count


def _pending(
    graph: CompiledStateGraph, checkpointer: BaseCheckpointSaver, claim_id: str | None = None
) -> list[tuple[str, StateSnapshot]]:
    thread_ids = dict.fromkeys(
        saved.config["configurable"]["thread_id"] for saved in checkpointer.list(None)
    )
    found = []
    for thread_id in thread_ids:
        snapshot = graph.get_state(_thread(thread_id))
        if snapshot.interrupts and claim_id in (None, snapshot.values.get("claim_id")):
            found.append((thread_id, snapshot))
    return sorted(found, key=lambda pair: pair[1].created_at or "")


def triage(
    claim_id: str,
    mode: Mode = "agent",
    checkpointer: BaseCheckpointSaver | None = None,
    deps: Deps | None = None,
    records: RecordStore | None = None,
) -> TriageRun:
    checkpointer = checkpointer or default_checkpointer()
    graph = build_graph(checkpointer, deps)
    pending = _pending(graph, checkpointer, claim_id)
    if pending:
        thread_id, snapshot = pending[0]
        if records is not None:
            _save_run(records, graph, thread_id)
        return _run_from_state(thread_id, snapshot)

    facts, policy_state = load_claim(claim_id, records)
    thread_id = str(uuid.uuid4())
    graph.invoke(
        {
            "run_id": uuid.uuid4().hex[:12],
            "claim_id": claim_id,
            "mode": mode,
            "policy_state": policy_state,
            "facts": facts.model_dump(mode="json"),
        },
        _thread(thread_id),
    )
    if records is not None:
        _save_run(records, graph, thread_id)
    return _run_from_state(thread_id, graph.get_state(_thread(thread_id)))


def list_pending_reviews(
    claim_id: str | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    deps: Deps | None = None,
) -> list[PendingReview]:
    checkpointer = checkpointer or default_checkpointer()
    graph = build_graph(checkpointer, deps)
    return [_pending_review(t, s) for t, s in _pending(graph, checkpointer, claim_id)]


def _pending_review(thread_id: str, snapshot: StateSnapshot) -> PendingReview:
    result = snapshot.values["result"]
    return PendingReview(
        thread_id=thread_id,
        claim_id=result["claim_id"],
        paused_at=snapshot.created_at or "",
        decided_by=result["decided_by"],
        fraud_score=result["fraud_score"],
        model_score=result["model_score"],
        review_payload=snapshot.interrupts[0].value,
    )


def _paused_snapshot(graph: CompiledStateGraph, thread_id: str) -> StateSnapshot:
    snapshot = graph.get_state(_thread(thread_id))
    if not snapshot.values:
        raise ReviewNotFound(f"no triage run has thread id {thread_id!r}")
    if not snapshot.interrupts:
        raise ReviewConflict(f"thread {thread_id!r} has no pending review")
    return snapshot


def get_review(
    thread_id: str,
    checkpointer: BaseCheckpointSaver | None = None,
    deps: Deps | None = None,
) -> PendingReview:
    graph = build_graph(checkpointer or default_checkpointer(), deps)
    return _pending_review(thread_id, _paused_snapshot(graph, thread_id))


def resume_review(
    thread_id: str,
    decision: ReviewDecision,
    checkpointer: BaseCheckpointSaver | None = None,
    deps: Deps | None = None,
    records: RecordStore | None = None,
) -> TriageRun:
    checkpointer = checkpointer or default_checkpointer()
    graph = build_graph(checkpointer, deps)
    _paused_snapshot(graph, thread_id)
    graph.invoke(Command(resume=decision.model_dump()), _thread(thread_id))
    if records is not None:
        _save_run(records, graph, thread_id)
    return _run_from_state(thread_id, graph.get_state(_thread(thread_id)))


def claim_status(claim_id: str, records: RecordStore) -> ClaimStatusView:
    stored = records.get_claim(claim_id)
    runs = records.runs_for(claim_id)
    if stored is None and not runs:
        raise ClaimNotFound(f"no claim has id {claim_id!r}")
    received_at = stored.submitted_at if stored is not None else runs[-1].created_at
    status: PolicyholderStatus
    if not runs:
        status = "Received"
    elif runs[0].resolution == "APPROVE":
        status = "Approved"
    else:
        status = "In review"
    return ClaimStatusView(claim_id=claim_id, received_at=received_at, status=status)


def submit_claim(
    claim: NewClaim,
    records: RecordStore,
    checkpointer: BaseCheckpointSaver | None = None,
    deps: Deps | None = None,
) -> ClaimStatusView:
    intake.check_new_claim(claim, intake.form_options())
    claim_id = records.add_claim(claim.policy_state, claim.to_facts()).claim_id
    try:
        triage(claim_id, "agent", checkpointer, deps, records)
    except Exception:
        log.exception("triage failed for new claim %s", claim_id)
    return claim_status(claim_id, records)


def list_claims(filters: ClaimFilters, records: RecordStore) -> ClaimList:
    everything = records.claim_summaries()
    counts = {"received": 0, "pending": 0, "decided": 0}
    for claim in everything:
        counts[claim.status] += 1
    return ClaimList(counts=counts, claims=filter_claims(everything, filters))


def claim_record(
    claim_id: str,
    records: RecordStore,
    checkpointer: BaseCheckpointSaver | None = None,
    deps: Deps | None = None,
) -> ClaimRecord:
    facts, policy_state = load_claim(claim_id, records)
    runs = records.runs_for(claim_id)
    stored = records.get_claim(claim_id)
    latest = None
    payload = None
    if runs:
        graph = build_graph(checkpointer or default_checkpointer(), deps)
        snapshot = graph.get_state(_thread(runs[0].thread_id))
        if "result" in snapshot.values:
            latest = _run_from_state(runs[0].thread_id, snapshot)
            payload = review_payload(
                claim_id, evidence_blocks(cast(ClaimState, snapshot.values)), latest.result
            )
    if stored is not None:
        received_at: str | None = stored.submitted_at
    else:
        received_at = runs[-1].created_at if runs else None
    return ClaimRecord(
        claim_id=claim_id,
        source=source_of(claim_id),
        policy_state=policy_state,
        received_at=received_at,
        facts=facts,
        runs=runs,
        latest=latest,
        review_payload=payload,
    )
