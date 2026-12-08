from collections.abc import Callable

from claimguard import config
from claimguard.schemas import ClaimFacts, RedFlag


def _major_damage(f: ClaimFacts) -> str | None:
    if f.incident_severity == "Major Damage":
        return "The incident caused major damage."
    return None


def _high_claim_to_premium(f: ClaimFacts) -> str | None:
    if f.claim_to_premium > config.HIGH_CLAIM_TO_PREMIUM:
        return (
            f"The claim is {f.claim_to_premium:.0f} times the annual premium "
            f"(the threshold is {config.HIGH_CLAIM_TO_PREMIUM})."
        )
    return None


def _early_claim(f: ClaimFacts) -> str | None:
    if 0 <= f.days_since_bind <= config.EARLY_CLAIM_DAYS:
        return f"The incident happened {f.days_since_bind} days after the policy was bound."
    return None


RULES: dict[str, Callable[[ClaimFacts], str | None]] = {
    "major_damage": _major_damage,
    "high_claim_to_premium": _high_claim_to_premium,
    "early_claim": _early_claim,
}


def find_red_flags(facts: ClaimFacts) -> list[RedFlag]:
    flags = []
    for name, rule in RULES.items():
        detail = rule(facts)
        if detail is not None:
            flags.append(RedFlag(name=name, detail=detail))
    return flags


def integrity_problems(facts: ClaimFacts) -> list[str]:
    f = facts
    problems = []
    if f.days_since_bind < 0:
        problems.append(f"The incident is {-f.days_since_bind} days before the policy was bound.")
    parts = f.injury_claim + f.property_claim + f.vehicle_claim
    if parts != f.total_claim_amount:
        problems.append(
            f"The injury, property and vehicle amounts sum to ${parts:,}, "
            f"not the total of ${f.total_claim_amount:,}."
        )
    amounts = {
        "total_claim_amount": f.total_claim_amount,
        "injury_claim": f.injury_claim,
        "property_claim": f.property_claim,
        "vehicle_claim": f.vehicle_claim,
    }
    negative = [name for name, value in amounts.items() if value < 0]
    if negative:
        problems.append(f"Negative amount: {', '.join(negative)}.")
    return problems


def is_fast_track(facts: ClaimFacts, red_flags: list[RedFlag], model_score: int) -> bool:
    return (
        facts.incident_severity == "Trivial Damage"
        and not red_flags
        and model_score < config.APPROVE_BELOW
    )
