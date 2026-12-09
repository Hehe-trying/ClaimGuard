from typing import Any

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


class OrderedCollection:
    def __init__(self, ids: list[str], distances: list[float]) -> None:
        self.ids, self.distances = ids, distances

    def query(self, n_results: int, **_: object) -> dict:
        ids = self.ids[:n_results]
        metas = [{"claim_id": i, "total_claim_amount": 1000, "fraud_reported": False} for i in ids]
        return {
            "documents": [["a situation"] * len(ids)],
            "metadatas": [metas],
            "distances": [self.distances[:n_results]],
        }


def ordered(ids: list[str], distances: list[float]) -> Any:
    return OrderedCollection(ids, distances)


def test_ties_are_broken_by_claim_id_whatever_order_chroma_returns(make_row, fake_embedder):
    facts = data.claim_facts(make_row())
    distances = [0.1, 0.2, 0.3, 0.3, 0.3, 0.3, 0.3, 0.5]
    one = ["C0001", "C0002", "C0009", "C0005", "C0007", "C0003", "C0004", "C0008"]
    other = [*one[:2], *reversed(one[2:7]), one[7]]
    picks = [
        [
            s.claim_id
            for s in similar.find_similar(
                facts,
                "C0123",
                collection=ordered(order, distances),
                embedder=fake_embedder,
            )
        ]
        for order in (one, other)
    ]
    assert picks[0] == picks[1] == ["C0001", "C0002", "C0003", "C0004", "C0005"]


def test_a_tie_past_the_fetched_candidates_raises(make_row, fake_embedder) -> None:
    ids = [f"C{i:04d}" for i in range(similar.CANDIDATES + 5)]
    collection = ordered(ids, [0.3] * len(ids))
    with pytest.raises(RuntimeError, match="tie"):
        similar.find_similar(
            data.claim_facts(make_row()), "C0123", collection=collection, embedder=fake_embedder
        )
