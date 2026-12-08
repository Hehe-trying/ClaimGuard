from claimguard import data, red_flags
from claimguard.schemas import RedFlag


def names(flags: list[RedFlag]) -> list[str]:
    return [flag.name for flag in flags]


def test_base_claim_has_only_major_damage(make_row) -> None:
    facts = data.claim_facts(make_row())
    assert names(red_flags.find_red_flags(facts)) == ["major_damage"]


def test_major_damage(make_row) -> None:
    assert "major_damage" not in names(
        red_flags.find_red_flags(data.claim_facts(make_row(incident_severity="Minor Damage")))
    )


def test_high_claim_to_premium(make_row) -> None:
    facts = data.claim_facts(make_row(policy_annual_premium=800.0))
    flags = red_flags.find_red_flags(facts)
    assert "high_claim_to_premium" in names(flags)
    assert "75 times" in flags[-1].detail


def test_early_claim_fires_within_30_days_only(make_row) -> None:
    def fires(bind: str) -> bool:
        facts = data.claim_facts(make_row(policy_bind_date=bind, incident_date="2015-02-03"))
        return "early_claim" in names(red_flags.find_red_flags(facts))

    assert fires("2015-01-24")
    assert fires("2015-01-04")
    assert not fires("2015-01-03")
    assert not fires("2015-02-10")


def test_clean_claim_has_no_integrity_problems(make_row) -> None:
    assert red_flags.integrity_problems(data.claim_facts(make_row())) == []


def test_incident_before_bind(make_row) -> None:
    facts = data.claim_facts(make_row(policy_bind_date="2015-02-10", incident_date="2015-02-03"))
    assert red_flags.integrity_problems(facts) == [
        "The incident is 7 days before the policy was bound."
    ]


def test_parts_that_do_not_sum(make_row) -> None:
    problems = red_flags.integrity_problems(data.claim_facts(make_row(vehicle_claim=40000)))
    assert problems == [
        "The injury, property and vehicle amounts sum to $55,000, not the total of $60,000."
    ]


def test_negative_amount(make_row) -> None:
    row = make_row(injury_claim=-1000, vehicle_claim=52000)
    assert red_flags.integrity_problems(data.claim_facts(row)) == ["Negative amount: injury_claim."]


def test_fast_track(make_row) -> None:
    trivial = data.claim_facts(make_row(incident_severity="Trivial Damage"))
    flags = red_flags.find_red_flags(trivial)
    assert flags == []
    assert red_flags.is_fast_track(trivial, flags, model_score=12)
    assert not red_flags.is_fast_track(trivial, flags, model_score=35)
    early = RedFlag(name="early_claim", detail="...")
    assert not red_flags.is_fast_track(trivial, [early], model_score=12)
    minor = data.claim_facts(make_row(incident_severity="Minor Damage"))
    assert not red_flags.is_fast_track(minor, [], model_score=12)
