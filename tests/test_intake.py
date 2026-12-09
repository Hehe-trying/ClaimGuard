from datetime import date, timedelta

import pandas as pd
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError

from claimguard import intake, service
from claimguard.records import RecordStore
from claimguard.schemas import ClaimStatusView, NewClaim
from tests.fakes import FakeLLM, make_deps, new_claim, reply


def no_classifier(facts):
    raise RuntimeError("no classifier")


def test_form_options_come_from_the_train_split(tmp_path, make_row):
    rows = [
        make_row(),
        make_row(
            claim_id="C0001",
            incident_type="Parked Car",
            collision_type=None,
            policy_state="OH",
            policy_csl="100/300",
            policy_deductable=500,
            auto_make="Honda",
            auto_model="Civic",
            auto_year=2001,
        ),
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "train.csv", index=False, na_rep="?")
    options = intake.form_options(tmp_path)
    assert options.collision_type == ["Front Collision"]
    assert options.policy_state == ["IN", "OH"] and options.policy_deductable == [500, 1000]
    assert options.auto_models == {"Honda": ["Civic"], "Volvo": ["V70"]}
    assert (options.auto_year_min, options.auto_year_max) == (2001, 2009)
    assert options.ranges["witnesses"] == (0, 3)
    assert options.ranges["number_of_vehicles_involved"] == (1, 4)


def test_to_facts_adds_up_the_total():
    facts = NewClaim.model_validate(new_claim()).to_facts()
    assert (
        facts.total_claim_amount == facts.injury_claim + facts.property_claim + facts.vehicle_claim
    )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"incident_type": "Vehicle Theft"}, "must be empty for a theft"),
        ({"collision_type": None}, "is required for a collision"),
        ({"incident_date": (date.today() + timedelta(days=1)).isoformat()}, "in the future"),
        ({"incident_date": "2009-01-01"}, "before policy_bind_date"),
        ({"witnesses": 4}, "less than or equal to 3"),
        ({"vehicle_claim": 0}, "greater than 0"),
        ({"police_report_available": "maybe"}, "police_report_available"),
    ],
)
def test_new_claim_rules(overrides, message):
    with pytest.raises(ValidationError, match=message):
        NewClaim.model_validate(new_claim(**overrides))


def test_a_parked_car_needs_no_collision_type():
    NewClaim.model_validate(
        new_claim(incident_type="Parked Car", collision_type=None, police_report_available=None)
    )


def test_unknown_values_are_all_reported(form_options):
    claim = NewClaim.model_validate(new_claim(policy_state="TX", auto_model="Civic"))
    with pytest.raises(intake.InvalidClaim) as error:
        intake.check_new_claim(claim, form_options)
    assert "policy_state: 'TX'" in str(error.value)
    assert "auto_model: 'Civic' is not a Volvo model" in str(error.value)


def test_submit_claim_saves_and_triages(
    form_options, passages, similar_claims, tmp_path, monkeypatch
):
    monkeypatch.setattr(intake, "form_options", lambda: form_options)
    store = RecordStore(tmp_path / "r.sqlite")
    deps = make_deps(
        passages, similar_claims, FakeLLM(reply(12, "APPROVE", cited=[])), model_score=20
    )
    claim = NewClaim.model_validate(new_claim(incident_severity="Minor Damage"))
    view = service.submit_claim(claim, store, InMemorySaver(), deps)
    assert (view.claim_id, view.status) == ("N0001", "Approved")
    assert store.runs_for("N0001")[0].source == "new"


def test_an_siu_referral_shows_as_in_review(
    form_options, passages, similar_claims, tmp_path, monkeypatch
):
    monkeypatch.setattr(intake, "form_options", lambda: form_options)
    store = RecordStore(tmp_path / "r.sqlite")
    deps = make_deps(passages, similar_claims, FakeLLM(reply(85, "ESCALATE_SIU")))
    claim = NewClaim.model_validate(new_claim())
    view = service.submit_claim(claim, store, InMemorySaver(), deps)
    assert view.status == "In review"
    assert store.runs_for("N0001")[0].resolution == "ESCALATE_SIU"


def test_a_failed_triage_still_receives_the_claim(
    form_options, passages, similar_claims, tmp_path, monkeypatch, caplog
):
    monkeypatch.setattr(intake, "form_options", lambda: form_options)
    store = RecordStore(tmp_path / "r.sqlite")
    deps = make_deps(passages, similar_claims, FakeLLM())
    deps.model_score = no_classifier
    claim = NewClaim.model_validate(new_claim())
    saver = InMemorySaver()
    view = service.submit_claim(claim, store, saver, deps)
    assert (view.claim_id, view.status) == ("N0001", "Received")
    assert store.runs_for("N0001") == []
    assert "triage failed for new claim N0001" in caplog.text
    deps.model_score = lambda facts: 50
    deps.complete = FakeLLM(reply(85, "ESCALATE_SIU"))
    service.triage("N0001", "agent", saver, deps, store)
    assert service.claim_status("N0001", store).status != "Received"


def test_the_policyholder_view_shows_no_triage_detail():
    assert set(ClaimStatusView.model_fields) == {"claim_id", "received_at", "status"}


def test_claim_status_of_an_unknown_claim(tmp_path):
    store = RecordStore(tmp_path / "r.sqlite")
    for claim_id in ("N0042", "C0123"):
        with pytest.raises(service.ClaimNotFound):
            service.claim_status(claim_id, store)
