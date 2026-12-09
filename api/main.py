import logging
from dataclasses import dataclass
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Request, Response
from fastapi.responses import JSONResponse
from langgraph.checkpoint.base import BaseCheckpointSaver
from pydantic import BaseModel

from claimguard import config, prompt, service, trace
from claimguard.graph import Deps
from claimguard.schemas import Mode, Outcome, PendingReview, ReviewDecision, TriageResult

logging.getLogger("claimguard").setLevel(logging.INFO)
trace.setup_tracing()

app = FastAPI(
    title="ClaimGuard",
    summary="Triages auto-insurance claims as APPROVE, REVIEW or ESCALATE_SIU. It never denies.",
    version="0.1.0",
)


class TriageResponse(BaseModel):
    thread_id: str
    pending_review: bool
    resolution: Outcome | None
    result: TriageResult
    review_decision: dict[str, Any] | None
    referral_packet: str | None


def _response(run: service.TriageRun) -> TriageResponse:
    return TriageResponse(
        thread_id=run.thread_id,
        pending_review=run.pending_review,
        resolution=run.resolution,
        result=run.result,
        review_decision=run.review_decision,
        referral_packet=run.referral_packet,
    )


@dataclass
class Backend:
    checkpointer: BaseCheckpointSaver
    deps: Deps | None = None


def backend() -> Backend:
    return Backend(service.default_checkpointer())


BackendDep = Annotated[Backend, Depends(backend)]


@app.exception_handler(service.ClaimNotFound)
@app.exception_handler(service.ReviewNotFound)
def not_found(request: Request, error: Exception) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(error)})


@app.exception_handler(service.ReviewConflict)
def conflict(request: Request, error: Exception) -> JSONResponse:
    return JSONResponse(status_code=409, content={"detail": str(error)})


@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "prompt_version": prompt.PROMPT_VERSION,
        "thresholds_version": config.THRESHOLDS_VERSION,
    }


@app.post("/claims/{claim_id}/triage", responses={202: {"description": "Paused for review"}})
def triage(
    claim_id: str, response: Response, b: BackendDep, mode: Mode = "agent"
) -> TriageResponse:
    run = service.triage(claim_id, mode, b.checkpointer, b.deps)
    if run.pending_review:
        response.status_code = 202
    return _response(run)


@app.get("/reviews")
def list_reviews(b: BackendDep, claim_id: str | None = None) -> list[PendingReview]:
    return service.list_pending_reviews(claim_id, b.checkpointer, b.deps)


@app.get("/reviews/{thread_id}")
def get_review(thread_id: str, b: BackendDep) -> PendingReview:
    return service.get_review(thread_id, b.checkpointer, b.deps)


@app.post("/reviews/{thread_id}")
def resume_review(thread_id: str, decision: ReviewDecision, b: BackendDep) -> TriageResponse:
    return _response(service.resume_review(thread_id, decision, b.checkpointer, b.deps))
