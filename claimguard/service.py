import functools
import sqlite3
import uuid
from dataclasses import dataclass, field
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, StateSnapshot

from claimguard import config, data
from claimguard.graph import Deps, build_graph
from claimguard.schemas import (
    ClaimFacts,
    Mode,
    Outcome,
    PendingReview,
    ReviewDecision,
    TriageResult,
)


class ClaimNotFound(LookupError):
    pass


class ReviewNotFound(LookupError):
    pass


class ReviewConflict(RuntimeError):
    pass


@dataclass
class TriageRun:
    thread_id: str
    result: TriageResult
    pending_review: bool
    resolution: Outcome | None
    review_decision: dict[str, Any] | None = None
    referral_packet: str | None = None
    llm_calls: list[dict[str, Any]] = field(default_factory=list)


@functools.cache
def default_checkpointer() -> SqliteSaver:
    config.CHECKPOINT_DB.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(config.CHECKPOINT_DB, check_same_thread=False))


def load_claim(claim_id: str) -> tuple[ClaimFacts, str]:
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
) -> TriageRun:
    checkpointer = checkpointer or default_checkpointer()
    graph = build_graph(checkpointer, deps)
    pending = _pending(graph, checkpointer, claim_id)
    if pending:
        thread_id, snapshot = pending[0]
        return _run_from_state(thread_id, snapshot)

    facts, policy_state = load_claim(claim_id)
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
) -> TriageRun:
    checkpointer = checkpointer or default_checkpointer()
    graph = build_graph(checkpointer, deps)
    _paused_snapshot(graph, thread_id)
    graph.invoke(Command(resume=decision.model_dump()), _thread(thread_id))
    return _run_from_state(thread_id, graph.get_state(_thread(thread_id)))
