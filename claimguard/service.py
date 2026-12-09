import uuid
from dataclasses import dataclass, field
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Checkpointer

from claimguard import data
from claimguard.graph import Deps, build_graph
from claimguard.schemas import ClaimFacts, Mode, TriageResult


@dataclass
class TriageRun:
    thread_id: str
    result: TriageResult
    referral_packet: str | None = None
    llm_calls: list[dict[str, Any]] = field(default_factory=list)


def load_claim(claim_id: str) -> tuple[ClaimFacts, str]:
    row, _split = data.find_claim(claim_id)
    return data.claim_facts(row), str(row["policy_state"])


def triage(
    claim_id: str,
    mode: Mode = "agent",
    checkpointer: Checkpointer | None = None,
    deps: Deps | None = None,
) -> TriageRun:
    facts, policy_state = load_claim(claim_id)
    graph = build_graph(checkpointer or InMemorySaver(), deps)
    thread_id = str(uuid.uuid4())
    state = graph.invoke(
        {
            "run_id": uuid.uuid4().hex[:12],
            "claim_id": claim_id,
            "mode": mode,
            "policy_state": policy_state,
            "facts": facts.model_dump(mode="json"),
        },
        {"configurable": {"thread_id": thread_id}},
    )
    return TriageRun(
        thread_id=thread_id,
        result=TriageResult.model_validate(state["result"]),
        referral_packet=state.get("referral_packet"),
        llm_calls=state.get("llm_calls", []),
    )
