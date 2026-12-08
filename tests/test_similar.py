import pandas as pd
import pytest

from claimguard import data, similar

SEVERITIES = ["Major Damage", "Minor Damage", "Total Loss"]


@pytest.fixture
def train_frame(make_row) -> pd.DataFrame:
    rows = []
    for i in range(30):
        total = 5000 + 3000 * i
        rows.append(
            make_row(
                claim_id=f"C{i:04d}",
                incident_severity=SEVERITIES[i % 3],
                incident_type="Vehicle Theft" if i % 2 else "Single Vehicle Collision",
                collision_type=None if i % 2 else "Front Collision",
                total_claim_amount=total,
                injury_claim=0,
                property_claim=0,
                vehicle_claim=total,
                fraud_reported="Y" if i % 4 == 0 else "N",
            )
        )
    return pd.DataFrame(rows)


@pytest.fixture
def collection(tmp_path, train_frame, fake_embedder):
    client = similar.embed.chroma_client(tmp_path / "chroma")
    return similar.index_claims(train_frame, "key-1", client, fake_embedder)


def test_same_severity_never_itself(collection, train_frame, fake_embedder) -> None:
    row = train_frame.iloc[0]
    found = similar.find_similar(
        data.claim_facts(row), row["claim_id"], collection=collection, embedder=fake_embedder
    )
    assert len(found) == similar.K
    assert row["claim_id"] not in {s.claim_id for s in found}
    majors = set(train_frame[train_frame.incident_severity == "Major Damage"].claim_id)
    assert {s.claim_id for s in found} <= majors


def test_outcomes_come_from_the_label(collection, train_frame, fake_embedder) -> None:
    row = train_frame.iloc[3]
    found = similar.find_similar(
        data.claim_facts(row), row["claim_id"], collection=collection, embedder=fake_embedder
    )
    labels = dict(zip(train_frame.claim_id, train_frame.fraud_reported.eq("Y"), strict=True))
    assert all(s.fraud_reported == labels[s.claim_id] for s in found)
    assert all(-1.0 <= s.score <= 1.0 for s in found)


def test_index_holds_only_the_frame_it_was_given(collection, train_frame) -> None:
    assert sorted(collection.get()["ids"]) == sorted(train_frame.claim_id)


def test_index_key_changes_with_the_train_file() -> None:
    assert similar.index_key("a" * 64) != similar.index_key("b" * 64)
