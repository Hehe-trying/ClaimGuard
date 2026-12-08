import numpy as np
import pandas as pd
import pytest

from claimguard import config, data
from claimguard.schemas import ClaimFacts


def test_claim_facts_model_matches_the_allow_list() -> None:
    assert tuple(ClaimFacts.model_fields) == config.CLAIM_FACTS


def test_claim_facts_converts_yes_no_and_missing(make_row) -> None:
    facts = data.claim_facts(make_row(police_report_available=np.nan, property_damage="YES"))
    assert facts.police_report_available is None
    assert facts.property_damage is True
    assert data.claim_facts(make_row(police_report_available="NO")).police_report_available is False


def test_claim_facts_keeps_none_as_a_value(make_row) -> None:
    facts = data.claim_facts(make_row(authorities_contacted="None"))
    assert facts.authorities_contacted == "None"


def test_claim_facts_rejects_an_unknown_category(make_row) -> None:
    with pytest.raises(ValueError):
        data.claim_facts(make_row(incident_severity="Catastrophic"))


def test_derived_values(make_row) -> None:
    facts = data.claim_facts(make_row(policy_bind_date="2015-01-01", incident_date="2015-01-21"))
    assert facts.days_since_bind == 20
    assert facts.claim_to_premium == pytest.approx(60000 / 1250.40)


def test_no_excluded_value_reaches_the_text(make_row, excluded_values) -> None:
    facts = data.claim_facts(make_row())
    for text in (data.build_narrative(facts), data.build_situation(facts)):
        for value in excluded_values:
            assert value not in text, f"excluded value {value!r} leaked into: {text}"


def test_narrative_wording(make_row) -> None:
    theft = data.claim_facts(
        make_row(
            incident_type="Vehicle Theft",
            collision_type=np.nan,
            authorities_contacted="None",
            witnesses=1,
        )
    )
    text = data.build_narrative(theft)
    assert "(no collision)" in text
    assert "No authorities were contacted" in text
    assert "1 witness," in text
    assert "$60,000" in text and "about 48 times" in text


def test_situation_is_the_short_signature(make_row) -> None:
    facts = data.claim_facts(make_row())
    assert data.build_situation(facts) == (
        "Single Vehicle Collision; Front Collision; Major Damage; "
        "authorities contacted: police; police report no; large claim"
    )


def test_incident_before_bind_is_described(make_row) -> None:
    facts = data.claim_facts(make_row(policy_bind_date="2015-02-10", incident_date="2015-02-03"))
    assert "7 days before the policy was bound" in data.build_narrative(facts)


def test_split_is_stratified_disjoint_and_repeatable() -> None:
    df = pd.DataFrame({"policy_number": range(1000), config.LABEL: ["Y"] * 250 + ["N"] * 750})
    train, test = data.stratified_split(df)
    assert (len(train), len(test)) == (800, 200)
    assert test[config.LABEL].eq("Y").sum() == 50
    assert set(train.index).isdisjoint(test.index)
    assert data.stratified_split(df)[1].index.equals(test.index)


def test_split_round_trips_missing_values(tmp_path, make_row) -> None:
    frame = pd.DataFrame([make_row(police_report_available=np.nan, authorities_contacted="None")])
    frame.to_csv(data.split_path("train", tmp_path), index=False, na_rep="?")
    back = data.load_split("train", tmp_path).iloc[0]
    assert pd.isna(back["police_report_available"])
    assert back["authorities_contacted"] == "None"


@pytest.mark.slow
def test_real_split_matches_the_research_fingerprint() -> None:
    train, test = data.stratified_split(data.load_raw())
    assert (len(train), int(train[config.LABEL].eq("Y").sum())) == (800, 198)
    assert (len(test), int(test[config.LABEL].eq("Y").sum())) == (200, 49)
    assert data.fingerprint(test["policy_number"]) == (
        "ebae9236a873719a18b2dc2930be870aa35e75942cc0a71364580fa9178abf81"
    )
    assert data.fingerprint(train["policy_number"]) == (
        "5a9fb491e92f8c89c66b96e58bfa385dcad576b7ae68955a849aac1df4b999fc"
    )
    assert list(test.index[:5]) == [6, 11, 16, 34, 45]


@pytest.mark.slow
def test_every_real_claim_builds_facts() -> None:
    df = data.load_raw()
    facts = [data.claim_facts(row) for _, row in df.iterrows()]
    assert len(facts) == 1000
    assert sum(f.days_since_bind < 0 for f in facts) == 1
