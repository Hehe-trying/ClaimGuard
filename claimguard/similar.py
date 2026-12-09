import argparse
import functools
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection

from claimguard import config, data, embed
from claimguard.rag import Embedder
from claimguard.schemas import ClaimFacts, SimilarClaim

COLLECTION = "similar_claims"
K = 5
CANDIDATES = 30
SITUATION_VERSION = "1"


def index_key(train_sha256: str) -> str:
    settings = {"model": embed.MODEL_NAME, "situation": SITUATION_VERSION, "train": train_sha256}
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def index_claims(
    frame: pd.DataFrame, key: str, client: ClientAPI, embedder: Embedder
) -> Collection:
    facts = [data.claim_facts(row) for _, row in frame.iterrows()]
    situations = [data.build_situation(f) for f in facts]
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    collection = client.create_collection(
        COLLECTION,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"index_key": key, "model": embed.MODEL_NAME},
        embedding_function=None,
    )
    collection.add(
        ids=list(frame["claim_id"]),
        embeddings=embedder(situations),  # type: ignore[arg-type]
        documents=situations,
        metadatas=[
            {
                "claim_id": claim_id,
                "incident_severity": f.incident_severity,
                "total_claim_amount": f.total_claim_amount,
                "fraud_reported": label == "Y",
            }
            for claim_id, f, label in zip(
                frame["claim_id"], facts, frame[config.LABEL], strict=True
            )
        ],
    )
    return collection


def build_index(
    client: ClientAPI | None = None,
    embedder: Embedder = embed.embed,
    train_path: Path = config.TRAIN_CSV,
    force: bool = False,
) -> int:
    client = client or embed.chroma_client()
    key = index_key(data.sha256_file(train_path))
    if not force and COLLECTION in [c.name for c in client.list_collections()]:
        existing = client.get_collection(COLLECTION)
        if (existing.metadata or {}).get("index_key") == key:
            return existing.count()
    frame = data.read_claims_csv(train_path)
    return index_claims(frame, key, client, embedder).count()


@functools.cache
def open_index() -> Collection:
    collection = embed.chroma_client().get_collection(COLLECTION)
    expected = index_key(data.sha256_file(config.TRAIN_CSV))
    if (collection.metadata or {}).get("index_key") != expected:
        raise RuntimeError("the similar-claims index is stale: run `--build`")
    return collection


def find_similar(
    facts: ClaimFacts,
    claim_id: str,
    k: int = K,
    collection: Collection | None = None,
    embedder: Embedder = embed.embed,
) -> list[SimilarClaim]:
    collection = collection or open_index()
    where: Any = {
        "$and": [
            {"incident_severity": facts.incident_severity},
            {"claim_id": {"$ne": claim_id}},
        ]
    }
    result = collection.query(
        query_embeddings=embedder([data.build_situation(facts)]),  # type: ignore[arg-type]
        n_results=max(k, CANDIDATES),
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    texts, metas = result["documents"][0], result["metadatas"][0]  # type: ignore[index]
    distances = result["distances"][0]  # type: ignore[index]
    ranked = sorted(
        zip(distances, texts, metas, strict=True), key=lambda c: (c[0], str(c[2]["claim_id"]))
    )
    if len(ranked) == max(k, CANDIDATES) and len(ranked) > k and ranked[-1][0] == ranked[k - 1][0]:
        raise RuntimeError(
            f"a tie at place {k} runs past {CANDIDATES} candidates: raise CANDIDATES"
        )
    return [
        SimilarClaim(
            claim_id=str(meta["claim_id"]),
            situation=text,
            total_claim_amount=int(meta["total_claim_amount"]),  # type: ignore[arg-type]
            fraud_reported=bool(meta["fraud_reported"]),
            score=round(1 - distance, 4),
        )
        for distance, text, meta in ranked[:k]
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or query the similar-claims index.")
    parser.add_argument("--build", action="store_true", help="index the train split if stale")
    parser.add_argument("--force", action="store_true", help="rebuild even if up to date")
    parser.add_argument("--claim", help="print the similar claims for a train claim id")
    args = parser.parse_args()
    if args.build or args.force:
        count = build_index(force=args.force)
        print(f"similar-claims index: {count} train claims")
    if args.claim:
        train = data.load_split("train")
        row = train[train["claim_id"] == args.claim].iloc[0]
        facts = data.claim_facts(row)
        print(f"{args.claim}: {data.build_situation(facts)}")
        for s in find_similar(facts, args.claim):
            outcome = "fraud reported" if s.fraud_reported else "no fraud reported"
            print(f"  {s.score:.3f}  {s.claim_id}  ${s.total_claim_amount:,}  {outcome}")


if __name__ == "__main__":
    main()
