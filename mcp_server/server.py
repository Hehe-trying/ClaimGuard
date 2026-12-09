import functools
import time
import uuid
from collections.abc import Callable
from typing import Annotated, Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from claimguard import rag, service, similar, trace
from claimguard.schemas import PendingReview, PolicyPassage, SimilarClaim, TriageRun

mcp = MCPServer("claimguard")
READ_ONLY = ToolAnnotations(read_only_hint=True)


def traced_tool[F: Callable[..., Any]](fn: F) -> F:
    @functools.wraps(fn)
    def wrapper(**arguments: Any) -> Any:
        start = time.perf_counter()
        with trace.tracer.start_as_current_span(f"mcp.{fn.__name__}"):
            out = fn(**arguments)
        state = {"run_id": f"mcp-{uuid.uuid4().hex[:12]}", "claim_id": arguments.get("claim_id")}
        trace.write_line(state, f"mcp.{fn.__name__}", {"arguments": arguments}, start)
        return out

    return wrapper  # type: ignore[return-value]


@mcp.tool(
    description="Search the auto-policy documents and return the 3 best-matching passages, with ids.",
    annotations=READ_ONLY,
)
@traced_tool
def search_policy(
    query: Annotated[str, Field(description="What to look for, e.g. 'duties after a theft'")],
    policy_state: Annotated[
        str | None,
        Field(description="OH, IL or IN to search that state's policy plus the ISO form"),
    ] = None,
) -> list[PolicyPassage]:
    if policy_state is not None and policy_state not in rag.state_documents():
        raise ToolError(f"policy_state must be one of {sorted(rag.state_documents())}")
    return rag.retrieve(query, policy_state, k=3)


@mcp.tool(
    description="The 5 past (train split) claims most like this one, of the same severity, with outcomes.",
    annotations=READ_ONLY,
)
@traced_tool
def find_similar_claims(
    claim_id: Annotated[str, Field(description="A claim id such as C0828")],
) -> list[SimilarClaim]:
    try:
        facts, _policy_state = service.load_claim(claim_id)
    except service.ClaimNotFound as error:
        raise ToolError(str(error)) from error
    return similar.find_similar(facts, claim_id)


@mcp.tool(
    description="Triage a claim as APPROVE, REVIEW or ESCALATE_SIU, with reasons and cited passages. A REVIEW pauses for a human adjuster; this server can't resolve it."
)
@traced_tool
def triage_claim(
    claim_id: Annotated[str, Field(description="A claim id such as C0828")],
) -> TriageRun:
    try:
        return service.triage(claim_id, records=service.default_records())
    except service.ClaimNotFound as error:
        raise ToolError(str(error)) from error


@mcp.tool(
    description="Claims paused in REVIEW, waiting for a human adjuster's decision, oldest first.",
    annotations=READ_ONLY,
)
@traced_tool
def list_pending_reviews() -> list[PendingReview]:
    return service.list_pending_reviews()


if __name__ == "__main__":
    mcp.run()
