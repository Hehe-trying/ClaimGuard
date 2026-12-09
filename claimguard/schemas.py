from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

IncidentType = Literal[
    "Single Vehicle Collision", "Multi-vehicle Collision", "Vehicle Theft", "Parked Car"
]
Severity = Literal["Trivial Damage", "Minor Damage", "Major Damage", "Total Loss"]
Authority = Literal["Police", "Fire", "Ambulance", "Other", "None"]
Outcome = Literal["APPROVE", "REVIEW", "ESCALATE_SIU"]
Mode = Literal["rules", "model", "agent"]
DecidedBy = Literal["integrity_check", "fast_track", "rules", "model", "agent", "fallback"]


class ClaimFacts(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    incident_type: IncidentType
    collision_type: str | None
    incident_severity: Severity
    authorities_contacted: Authority
    police_report_available: bool | None
    witnesses: int
    bodily_injuries: int
    number_of_vehicles_involved: int
    property_damage: bool | None
    incident_hour_of_the_day: int
    incident_date: date
    total_claim_amount: int
    injury_claim: int
    property_claim: int
    vehicle_claim: int
    policy_bind_date: date
    policy_csl: str
    policy_deductable: int
    policy_annual_premium: float
    auto_make: str
    auto_model: str
    auto_year: int

    @property
    def days_since_bind(self) -> int:
        return (self.incident_date - self.policy_bind_date).days

    @property
    def claim_to_premium(self) -> float:
        return self.total_claim_amount / self.policy_annual_premium


class RedFlag(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    detail: str


class PolicyPassage(BaseModel):
    id: str
    doc: str
    state: str
    page: int
    heading: str
    text: str
    score: float | None = None


class SimilarClaim(BaseModel):
    claim_id: str
    situation: str
    total_claim_amount: int
    fraud_reported: bool
    score: float


class EvidenceBlock(BaseModel):
    source: Literal["claim_facts", "red_flags", "model_score", "policy_passages", "similar_claims"]
    summary: str
    signals: list[str]
    score: float | None = None
    items: list[dict[str, Any]] = []


class Assessment(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "description": "What the LLM writes, and nothing more. Code turns it into a triage outcome."
        },
    )

    proposed_outcome: Outcome
    fraud_score: int = Field(ge=0, le=100)
    reasons: list[str]
    cited_passage_ids: list[str]
    coverage_notes: list[str]


class Provenance(BaseModel):
    model: str | None
    prompt_version: str
    thresholds_version: str
    data_sha256: str


class TriageResult(BaseModel):
    claim_id: str
    run_id: str
    mode: Mode
    triage_outcome: Outcome
    decided_by: DecidedBy
    fraud_score: int | None
    model_score: int
    llm_score: int | None
    reasons: list[str]
    cited_passage_ids: list[str]
    dropped_citation_ids: list[str]
    coverage_notes: list[str]
    fallback: bool
    provenance: Provenance


class ReviewDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    decision: Literal["APPROVE", "ESCALATE_SIU"]
    note: str = Field(min_length=1)


class PendingReview(BaseModel):
    thread_id: str
    claim_id: str
    paused_at: str
    decided_by: DecidedBy
    fraud_score: int | None
    model_score: int
    review_payload: dict[str, Any]


class TriageRun(BaseModel):
    thread_id: str
    result: TriageResult
    pending_review: bool
    resolution: Outcome | None
    review_decision: dict[str, Any] | None = None
    referral_packet: str | None = None
    llm_calls: list[dict[str, Any]] = []


ClaimSource = Literal["dataset", "new"]
RunStatus = Literal["pending", "decided"]


class RunRecord(BaseModel):
    thread_id: str
    claim_id: str
    source: ClaimSource
    mode: Mode
    incident_severity: Severity
    policy_state: str
    triage_outcome: Outcome
    decided_by: DecidedBy
    fraud_score: int | None
    model_score: int
    status: RunStatus
    resolution: Outcome | None
    review_decision: Literal["APPROVE", "ESCALATE_SIU"] | None
    review_note: str | None
    reviewed_at: str | None
    created_at: str
    updated_at: str


class StoredClaim(BaseModel):
    claim_id: str
    policy_state: str
    facts: ClaimFacts
    submitted_at: str


class NewClaim(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    incident_type: IncidentType
    collision_type: str | None
    incident_severity: Severity
    authorities_contacted: Authority
    police_report_available: bool | None
    witnesses: int = Field(ge=0, le=3)
    bodily_injuries: int = Field(ge=0, le=2)
    number_of_vehicles_involved: int = Field(ge=1, le=4)
    property_damage: bool | None
    incident_hour_of_the_day: int = Field(ge=0, le=23)
    incident_date: date
    injury_claim: int = Field(ge=0)
    property_claim: int = Field(ge=0)
    vehicle_claim: int = Field(gt=0)
    policy_bind_date: date
    policy_csl: str
    policy_deductable: int
    policy_annual_premium: float = Field(gt=0)
    auto_make: str
    auto_model: str
    auto_year: int
    policy_state: str

    @model_validator(mode="after")
    def _check_dates_and_collision(self) -> "NewClaim":
        is_collision = self.incident_type in ("Single Vehicle Collision", "Multi-vehicle Collision")
        if is_collision and self.collision_type is None:
            raise ValueError("collision_type is required for a collision")
        if not is_collision and self.collision_type is not None:
            raise ValueError("collision_type must be empty for a theft or a parked car")
        if self.incident_date > date.today():
            raise ValueError("incident_date can't be in the future")
        if self.incident_date < self.policy_bind_date:
            raise ValueError("incident_date can't be before policy_bind_date")
        return self

    def to_facts(self) -> ClaimFacts:
        values = self.model_dump(exclude={"policy_state"})
        total = self.injury_claim + self.property_claim + self.vehicle_claim
        return ClaimFacts(**values, total_claim_amount=total)


class FormOptions(BaseModel):
    incident_type: list[str]
    collision_type: list[str]
    incident_severity: list[str]
    authorities_contacted: list[str]
    policy_state: list[str]
    policy_csl: list[str]
    policy_deductable: list[int]
    auto_models: dict[str, list[str]]
    auto_year_min: int
    auto_year_max: int
    ranges: dict[str, tuple[int, int]]


PolicyholderStatus = Literal["Received", "Approved", "In review"]


class ClaimStatusView(BaseModel):
    claim_id: str
    received_at: str
    status: PolicyholderStatus


ClaimStatus = Literal["received", "pending", "decided"]


class ClaimSummary(BaseModel):
    claim_id: str
    source: ClaimSource
    status: ClaimStatus
    incident_severity: Severity
    policy_state: str
    received_at: str
    latest_run: RunRecord | None


class ClaimFilters(BaseModel):
    status: ClaimStatus | None = None
    resolution: Literal["APPROVE", "ESCALATE_SIU"] | None = None
    decided_by: DecidedBy | Literal["adjuster"] | None = None
    severity: Severity | None = None
    state: str | None = None
    source: ClaimSource | None = None
    q: str | None = None
    received_from: date | None = None
    received_to: date | None = None

    @field_validator("*", mode="before")
    @classmethod
    def blank_means_no_filter(cls, value: Any) -> Any:
        return None if value == "" else value


class ClaimList(BaseModel):
    counts: dict[str, int]
    claims: list[ClaimSummary]


class ClaimRecord(BaseModel):
    claim_id: str
    source: ClaimSource
    policy_state: str
    received_at: str | None
    facts: ClaimFacts
    runs: list[RunRecord]
    latest: TriageRun | None
    review_payload: dict[str, Any] | None
