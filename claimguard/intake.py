import functools
from pathlib import Path
from typing import Any

from claimguard import config, data
from claimguard.schemas import FormOptions, NewClaim

RANGE_FIELDS = (
    "witnesses",
    "bodily_injuries",
    "number_of_vehicles_involved",
    "incident_hour_of_the_day",
)


class InvalidClaim(ValueError):
    pass


@functools.cache
def form_options(directory: Path = config.PROCESSED_DIR) -> FormOptions:
    train = data.load_split("train", directory)

    def unique(column: str) -> list:
        return sorted(train[column].dropna().unique().tolist())

    properties = NewClaim.model_json_schema()["properties"]
    ranges = {
        name: (properties[name]["minimum"], properties[name]["maximum"]) for name in RANGE_FIELDS
    }
    auto_models = {
        make: sorted(group["auto_model"].unique().tolist())
        for make, group in train.groupby("auto_make")
    }
    return FormOptions(
        incident_type=unique("incident_type"),
        collision_type=unique("collision_type"),
        incident_severity=unique("incident_severity"),
        authorities_contacted=unique("authorities_contacted"),
        policy_state=unique("policy_state"),
        policy_csl=unique("policy_csl"),
        policy_deductable=[int(value) for value in unique("policy_deductable")],
        auto_models=dict(sorted(auto_models.items())),
        auto_year_min=int(train["auto_year"].min()),
        auto_year_max=int(train["auto_year"].max()),
        ranges=ranges,
    )


def check_new_claim(claim: NewClaim, options: FormOptions) -> None:
    problems = []
    choices: dict[str, list[Any]] = {
        "incident_type": options.incident_type,
        "collision_type": options.collision_type,
        "incident_severity": options.incident_severity,
        "authorities_contacted": options.authorities_contacted,
        "policy_state": options.policy_state,
        "policy_csl": options.policy_csl,
        "policy_deductable": options.policy_deductable,
    }
    for field, allowed in choices.items():
        value = getattr(claim, field)
        if field == "collision_type" and value is None:
            continue
        if value not in allowed:
            problems.append(f"{field}: {value!r} is not one of {', '.join(map(str, allowed))}")
    models = options.auto_models.get(claim.auto_make)
    if models is None:
        known = ", ".join(options.auto_models)
        problems.append(f"auto_make: {claim.auto_make!r} is not one of {known}")
    elif claim.auto_model not in models:
        problems.append(f"auto_model: {claim.auto_model!r} is not a {claim.auto_make} model")
    if not options.auto_year_min <= claim.auto_year <= options.auto_year_max:
        problems.append(
            f"auto_year: must be between {options.auto_year_min} and {options.auto_year_max}"
        )
    if problems:
        raise InvalidClaim("; ".join(problems))
