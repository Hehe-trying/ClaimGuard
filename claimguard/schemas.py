from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict

IncidentType = Literal[
    "Single Vehicle Collision", "Multi-vehicle Collision", "Vehicle Theft", "Parked Car"
]
Severity = Literal["Trivial Damage", "Minor Damage", "Major Damage", "Total Loss"]
Authority = Literal["Police", "Fire", "Ambulance", "Other", "None"]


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
