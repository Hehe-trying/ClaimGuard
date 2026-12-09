import argparse
import hashlib
import urllib.request
from pathlib import Path
from typing import Literal

import pandas as pd

from claimguard import config
from claimguard.schemas import ClaimFacts

Split = Literal["train", "test"]

_YES_NO = {"YES": True, "NO": False}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(path: Path = config.RAW_CSV) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(config.CSV_URL, timeout=60) as response:
            path.write_bytes(response.read())
    actual = sha256_file(path)
    if actual != config.CSV_SHA256:
        raise ValueError(f"{path} has sha256 {actual}, expected {config.CSV_SHA256}")


def read_claims_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, na_values=["?"], keep_default_na=False)


def load_raw(path: Path = config.RAW_CSV) -> pd.DataFrame:
    df = read_claims_csv(path)
    df = df.drop(columns=["_c39"], errors="ignore")
    df = df.rename(columns={"capital-gains": "capital_gains", "capital-loss": "capital_loss"})
    df.insert(0, "claim_id", [f"C{i:04d}" for i in df.index])
    return df


def stratified_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    frac = config.TEST_SIZE / len(df)
    test = df.groupby(config.LABEL, group_keys=False).sample(frac=frac, random_state=config.SEED)
    train = df.drop(index=test.index)
    return train.sort_index(), test.sort_index()


def split_path(split: Split, directory: Path = config.PROCESSED_DIR) -> Path:
    return directory / f"{split}.csv"


def write_splits(directory: Path = config.PROCESSED_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, test = stratified_split(load_raw())
    directory.mkdir(parents=True, exist_ok=True)
    train.to_csv(split_path("train", directory), index=False, na_rep="?")
    test.to_csv(split_path("test", directory), index=False, na_rep="?")
    return train, test


def load_split(split: Split, directory: Path = config.PROCESSED_DIR) -> pd.DataFrame:
    return read_claims_csv(split_path(split, directory))


def find_claim(claim_id: str, directory: Path = config.PROCESSED_DIR) -> tuple[pd.Series, Split]:
    splits: tuple[Split, ...] = ("train", "test")
    for split in splits:
        frame = load_split(split, directory)
        match = frame[frame["claim_id"] == claim_id]
        if len(match):
            return match.iloc[0], split
    raise KeyError(f"no claim {claim_id!r} in the train or test split")


def claim_facts(row: pd.Series) -> ClaimFacts:
    values: dict[str, object] = {}
    for name in config.CLAIM_FACTS:
        value = row[name]
        if pd.isna(value):
            value = None
        elif name in ("police_report_available", "property_damage"):
            value = _YES_NO[value]
        values[name] = value
    return ClaimFacts.model_validate(values)


def amount_band(total: int) -> str:
    if total < 10_000:
        return "small claim"
    if total < 40_000:
        return "medium claim"
    if total < 70_000:
        return "large claim"
    return "very large claim"


def _count(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def _yes_no(value: bool | None) -> str:
    return "not recorded" if value is None else ("yes" if value else "no")


def _authorities(facts: ClaimFacts) -> str:
    if facts.authorities_contacted == "None":
        return "No authorities were contacted"
    return f"Authorities contacted: {facts.authorities_contacted}"


def _time_since_bind(days: int) -> str:
    if days < 0:
        return f"{-days} days before the policy was bound"
    if days < 365:
        return f"{days} days after the policy was bound"
    return f"{days / 365.25:.1f} years after the policy was bound"


def build_narrative(facts: ClaimFacts) -> str:
    f = facts
    collision = f.collision_type or "no collision"
    return " ".join(
        [
            f"{f.incident_type} ({collision}), {f.incident_severity}.",
            f"{_authorities(f)}; police report available: {_yes_no(f.police_report_available)}.",
            f"{_count(f.witnesses, 'witness', 'witnesses')},",
            f"{_count(f.bodily_injuries, 'bodily injury', 'bodily injuries')},",
            f"{_count(f.number_of_vehicles_involved, 'vehicle', 'vehicles')} involved;",
            f"property damage: {_yes_no(f.property_damage)}.",
            f"A {amount_band(f.total_claim_amount)} of ${f.total_claim_amount:,}",
            f"(injury ${f.injury_claim:,}, property ${f.property_claim:,},",
            f"vehicle ${f.vehicle_claim:,}), about {f.claim_to_premium:.0f} times",
            f"the annual premium of ${f.policy_annual_premium:,.0f}.",
            f"Deductible ${f.policy_deductable:,}; liability limits {f.policy_csl}.",
            f"The incident happened at hour {f.incident_hour_of_the_day},",
            f"{_time_since_bind(f.days_since_bind)}.",
            f"Vehicle: {f.auto_year} {f.auto_make} {f.auto_model}.",
        ]
    )


def build_situation(facts: ClaimFacts) -> str:
    f = facts
    report = _yes_no(f.police_report_available)
    return (
        f"{f.incident_type}; {f.collision_type or 'no collision'}; {f.incident_severity}; "
        f"{_authorities(f).lower()}; police report {report}; {amount_band(f.total_claim_amount)}"
    )


def fingerprint(policy_numbers: pd.Series) -> str:
    joined = ",".join(str(x) for x in sorted(policy_numbers))
    return hashlib.sha256(joined.encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and split the claims CSV.")
    parser.add_argument("--download", action="store_true", help="fetch the CSV and check it")
    parser.add_argument("--split", action="store_true", help="write the 800/200 split")
    args = parser.parse_args()
    if args.download:
        download()
        print(f"{config.RAW_CSV.relative_to(config.ROOT)}: sha256 OK")
    if args.split:
        train, test = write_splits()
        for split, frame in (("train", train), ("test", test)):
            frauds = int(frame[config.LABEL].eq("Y").sum())
            print(
                f"{split}: {len(frame)} claims, {frauds} fraud, "
                f"fingerprint {fingerprint(frame['policy_number'])[:12]}"
            )


if __name__ == "__main__":
    main()
