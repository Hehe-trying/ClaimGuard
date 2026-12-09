import hashlib
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

_BASE_ROW: dict[str, Any] = {
    "claim_id": "C0123",
    "months_as_customer": 217,
    "age": 41,
    "policy_number": 908172,
    "policy_bind_date": "2010-03-14",
    "policy_state": "IN",
    "policy_csl": "250/500",
    "policy_deductable": 1000,
    "policy_annual_premium": 1250.40,
    "umbrella_limit": 6000000,
    "insured_zip": 470312,
    "insured_sex": "FEMALE",
    "insured_education_level": "Masters",
    "insured_occupation": "tech-support",
    "insured_hobbies": "kayaking",
    "insured_relationship": "unmarried",
    "capital_gains": 41700,
    "capital_loss": -27300,
    "incident_date": "2015-02-03",
    "incident_type": "Single Vehicle Collision",
    "collision_type": "Front Collision",
    "incident_severity": "Major Damage",
    "authorities_contacted": "Police",
    "incident_state": "WV",
    "incident_city": "Springfield",
    "incident_location": "4417 Maple Lane",
    "incident_hour_of_the_day": 22,
    "number_of_vehicles_involved": 1,
    "property_damage": "YES",
    "bodily_injuries": 2,
    "witnesses": 1,
    "police_report_available": "NO",
    "total_claim_amount": 60000,
    "injury_claim": 6000,
    "property_claim": 9000,
    "vehicle_claim": 45000,
    "auto_make": "Volvo",
    "auto_model": "V70",
    "auto_year": 2009,
    "fraud_reported": "Y",
}

_EXCLUDED_VALUES = [
    "FEMALE",
    "Masters",
    "tech-support",
    "kayaking",
    "unmarried",
    "WV",
    "Springfield",
    "4417 Maple Lane",
    "470312",
    "908172",
    "41700",
    "41,700",
]


@pytest.fixture
def make_row() -> Callable[..., pd.Series]:
    def _make(**overrides: Any) -> pd.Series:
        return pd.Series({**_BASE_ROW, **overrides})

    return _make


@pytest.fixture
def excluded_values() -> list[str]:
    return _EXCLUDED_VALUES


def _fake_embed(texts: list[str]) -> list[list[float]]:
    vectors = []
    for text in texts:
        vector = [0.0] * 64
        for word in re.findall(r"[a-z]+", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1.0
        norm = math.sqrt(sum(x * x for x in vector)) or 1.0
        vectors.append([x / norm for x in vector])
    return vectors


@pytest.fixture
def fake_embedder() -> Callable[[list[str]], list[list[float]]]:
    return _fake_embed


_PASSAGES = [
    {
        "id": "test-in-doc:p004:k01",
        "doc": "test-in-doc",
        "state": "IN",
        "page": 4,
        "heading": "Duties After A Loss",
        "text": "[Duties After A Loss] You must tell us promptly how, when and where it happened.",
        "score": 0.61,
    },
    {
        "id": "test-iso-doc:p009:k02",
        "doc": "test-iso-doc",
        "state": "ISO",
        "page": 9,
        "heading": "Limit Of Liability",
        "text": "[Limit Of Liability] We pay no more than the actual cash value of the car.",
        "score": 0.55,
    },
]
_SIMILAR = [
    {
        "claim_id": f"C09{i:02d}",
        "situation": "Single Vehicle Collision; Front Collision; Major Damage; authorities "
        "contacted: police; police report no; large claim",
        "total_claim_amount": 50000 + 1000 * i,
        "fraud_reported": i % 2 == 0,
        "score": 0.99 - i / 100,
    }
    for i in range(5)
]


@pytest.fixture
def passages() -> list[Any]:
    from claimguard.schemas import PolicyPassage

    return [PolicyPassage.model_validate(p) for p in _PASSAGES]


@pytest.fixture
def similar_claims() -> list[Any]:
    from claimguard.schemas import SimilarClaim

    return [SimilarClaim.model_validate(s) for s in _SIMILAR]


@pytest.fixture(autouse=True)
def records_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from claimguard import config

    path = tmp_path / "records" / "claimguard.sqlite"
    monkeypatch.setattr(config, "RECORDS_DB", path)
    return path


@pytest.fixture
def facts(make_row: Callable[..., pd.Series]) -> Any:
    from claimguard import data

    return data.claim_facts(make_row())


@pytest.fixture
def make_run() -> Callable[..., Any]:
    from claimguard.schemas import RunRecord

    def _make(**overrides: Any) -> RunRecord:
        values: dict[str, Any] = {
            "thread_id": "t1",
            "claim_id": "C0123",
            "source": "dataset",
            "mode": "agent",
            "incident_severity": "Major Damage",
            "policy_state": "IN",
            "triage_outcome": "REVIEW",
            "decided_by": "agent",
            "fraud_score": 55,
            "model_score": 50,
            "status": "pending",
            "resolution": None,
            "review_decision": None,
            "review_note": None,
            "reviewed_at": None,
            "created_at": "2026-12-09T10:00:00+00:00",
            "updated_at": "2026-12-09T10:00:00+00:00",
        }
        return RunRecord(**{**values, **overrides})

    return _make


@pytest.fixture
def claims(make_row: Callable[..., pd.Series], monkeypatch: pytest.MonkeyPatch) -> Any:
    from claimguard import data, service

    rows = {
        "C0123": make_row(),
        "C0456": make_row(claim_id="C0456", incident_severity="Minor Damage"),
    }
    monkeypatch.setattr(
        service,
        "load_claim",
        lambda claim_id, records=None: (data.claim_facts(rows[claim_id]), "IN"),
    )
    return rows


@pytest.fixture
def deps(passages: Any, similar_claims: Any) -> Any:
    from tests.fakes import FakeLLM, make_deps, reply

    return make_deps(passages, similar_claims, FakeLLM(*[reply(55)] * 5))


@pytest.fixture
def form_options() -> Any:
    from claimguard.schemas import FormOptions

    return FormOptions(
        incident_type=[
            "Multi-vehicle Collision",
            "Parked Car",
            "Single Vehicle Collision",
            "Vehicle Theft",
        ],
        collision_type=["Front Collision", "Rear Collision", "Side Collision"],
        incident_severity=["Major Damage", "Minor Damage", "Total Loss", "Trivial Damage"],
        authorities_contacted=["Ambulance", "Fire", "None", "Other", "Police"],
        policy_state=["IL", "IN", "OH"],
        policy_csl=["100/300", "250/500", "500/1000"],
        policy_deductable=[500, 1000, 2000],
        auto_models={"Honda": ["Civic"], "Volvo": ["V70"]},
        auto_year_min=1995,
        auto_year_max=2015,
        ranges={
            "witnesses": (0, 3),
            "bodily_injuries": (0, 2),
            "number_of_vehicles_involved": (1, 4),
            "incident_hour_of_the_day": (0, 23),
        },
    )
