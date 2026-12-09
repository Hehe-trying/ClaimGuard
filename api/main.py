import logging
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, FastAPI, Query, Request, Response
from fastapi.responses import JSONResponse
from langgraph.checkpoint.base import BaseCheckpointSaver

from claimguard import config, intake, prompt, service, trace
from claimguard.graph import Deps
from claimguard.records import RecordStore
from claimguard.schemas import (
    ClaimFilters,
    ClaimList,
    ClaimRecord,
    ClaimStatusView,
    FormOptions,
    Mode,
    NewClaim,
    PendingReview,
    ReviewDecision,
    TriageRun,
)

logging.getLogger("claimguard").setLevel(logging.INFO)
trace.setup_tracing()

app = FastAPI(
    title="ClaimGuard",
    summary="Triages auto-insurance claims as APPROVE, REVIEW or ESCALATE_SIU. It never denies.",
    version="0.1.0",
)


@dataclass
class Backend:
    checkpointer: BaseCheckpointSaver
    records: RecordStore
    deps: Deps | None = None


def backend() -> Backend:
    return Backend(service.default_checkpointer(), service.default_records())


BackendDep = Annotated[Backend, Depends(backend)]


@app.exception_handler(service.ClaimNotFound)
@app.exception_handler(service.ReviewNotFound)
def not_found(request: Request, error: Exception) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(error)})


@app.exception_handler(service.ReviewConflict)
def conflict(request: Request, error: Exception) -> JSONResponse:
    return JSONResponse(status_code=409, content={"detail": str(error)})


@app.exception_handler(intake.InvalidClaim)
def invalid_claim(request: Request, error: Exception) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": str(error)})


@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "prompt_version": prompt.PROMPT_VERSION,
        "thresholds_version": config.THRESHOLDS_VERSION,
    }


@app.get("/claims/form-options")
def get_form_options() -> FormOptions:
    return intake.form_options()


@app.post("/claims", status_code=201)
def file_claim(claim: NewClaim, b: BackendDep) -> ClaimStatusView:
    return service.submit_claim(claim, b.records, b.checkpointer, b.deps)


@app.get("/claims")
def list_claims(filters: Annotated[ClaimFilters, Query()], b: BackendDep) -> ClaimList:
    return service.list_claims(filters, b.records)


@app.get("/claims/{claim_id}/status")
def get_claim_status(claim_id: str, b: BackendDep) -> ClaimStatusView:
    return service.claim_status(claim_id, b.records)


@app.get("/claims/{claim_id}")
def get_claim_record(claim_id: str, b: BackendDep) -> ClaimRecord:
    return service.claim_record(claim_id, b.records, b.checkpointer, b.deps)


@app.post("/claims/{claim_id}/triage", responses={202: {"description": "Paused for review"}})
def triage(claim_id: str, response: Response, b: BackendDep, mode: Mode = "agent") -> TriageRun:
    run = service.triage(claim_id, mode, b.checkpointer, b.deps, b.records)
    if run.pending_review:
        response.status_code = 202
    return run


@app.get("/reviews")
def list_reviews(b: BackendDep, claim_id: str | None = None) -> list[PendingReview]:
    return service.list_pending_reviews(claim_id, b.checkpointer, b.deps)


@app.get("/reviews/{thread_id}")
def get_review(thread_id: str, b: BackendDep) -> PendingReview:
    return service.get_review(thread_id, b.checkpointer, b.deps)


@app.post("/reviews/{thread_id}")
def resume_review(thread_id: str, decision: ReviewDecision, b: BackendDep) -> TriageRun:
    return service.resume_review(thread_id, decision, b.checkpointer, b.deps, b.records)
