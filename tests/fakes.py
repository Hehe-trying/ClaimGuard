from typing import Any

import httpx2
import openai

from claimguard import llm
from claimguard.graph import Deps
from claimguard.schemas import ReviewDecision

INVALID = "invalid"
API_ERROR = "api_error"
PASSAGE = "test-in-doc:p004:k01"
APPROVE = ReviewDecision(decision="APPROVE", note="Repair invoice checked; damage matches.")
ESCALATE = ReviewDecision(decision="ESCALATE_SIU", note="Photos contradict the reported impact.")


def reply(score: int, outcome: str = "REVIEW", cited: list[str] | None = None) -> dict:
    return {
        "proposed_outcome": outcome,
        "fraud_score": score,
        "reasons": ["Major damage on a large claim."],
        "cited_passage_ids": [PASSAGE] if cited is None else cited,
        "coverage_notes": [],
    }


class FakeLLM:
    def __init__(self, *script: dict | str) -> None:
        self.script = list(script)
        self.messages: list[list[dict[str, str]]] = []

    def __call__(self, messages, schema):
        self.messages.append(messages)
        step = self.script.pop(0)
        usage = llm.Usage(input_tokens=1200, output_tokens=90)
        if step == INVALID:
            raise llm.InvalidReply("fraud_score: must be at most 100", "{}", usage, 800, "fake")
        if step == API_ERROR:
            raise openai.APIConnectionError(request=httpx2.Request("POST", "http://test"))
        return llm.Completion(schema.model_validate(step), usage, 800, False, "key", "fake")


def make_deps(passages, similar_claims, fake: FakeLLM, model_score: int = 50) -> Deps:
    return Deps(
        model_score=lambda facts: model_score,
        retrieve=lambda facts, flags, state: passages,
        find_similar=lambda facts, claim_id: similar_claims,
        complete=fake,
        data_sha256="0" * 64,
    )


def new_claim(**overrides: Any) -> dict:
    payload: dict[str, Any] = {
        "incident_type": "Single Vehicle Collision",
        "collision_type": "Front Collision",
        "incident_severity": "Major Damage",
        "authorities_contacted": "Police",
        "police_report_available": False,
        "witnesses": 1,
        "bodily_injuries": 2,
        "number_of_vehicles_involved": 1,
        "property_damage": True,
        "incident_hour_of_the_day": 22,
        "incident_date": "2015-02-03",
        "injury_claim": 6000,
        "property_claim": 9000,
        "vehicle_claim": 45000,
        "policy_bind_date": "2010-03-14",
        "policy_csl": "250/500",
        "policy_deductable": 1000,
        "policy_annual_premium": 1250.40,
        "auto_make": "Volvo",
        "auto_model": "V70",
        "auto_year": 2009,
        "policy_state": "IN",
    }
    return {**payload, **overrides}
