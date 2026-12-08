import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from claimguard import rag
from claimguard.schemas import PolicyPassage

DEV = Path(__file__).parent / "rag_dev_questions.jsonl"
HELD_OUT = Path(__file__).parent / "rag_questions.jsonl"
DEPTH = 10

Search = Callable[[str, list[str] | None, int], list[PolicyPassage]]


def load_questions(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def first_hit(passages: list[PolicyPassage], question: dict[str, Any]) -> int | None:
    pages = set(question["pages"]) | set(question.get("also_ok", []))
    for rank, passage in enumerate(passages, start=1):
        if passage.doc == question["source"] and passage.page in pages:
            return rank
    return None


def filters_for(question: dict[str, Any], state_docs: list[str]) -> list[list[str] | None]:
    if question["source"] == rag.ISO_DOC:
        return [[doc, rag.ISO_DOC] for doc in state_docs]
    return [[question["source"], rag.ISO_DOC]]


def evaluate(path: Path, search: Search, filtered: bool = True) -> dict[str, Any]:
    state_docs = sorted(rag.state_documents().values())
    rows = []
    for question in load_questions(path):
        filters = filters_for(question, state_docs) if filtered else [None]
        ranks = [first_hit(search(question["question"], docs, DEPTH), question) for docs in filters]
        rows.append(
            {
                "id": question["id"],
                "hit1": sum(r == 1 for r in ranks) / len(ranks),
                "hit3": sum(r is not None and r <= 3 for r in ranks) / len(ranks),
                "mrr": sum(1 / r for r in ranks if r is not None) / len(ranks),
            }
        )
    summary = {
        k: round(sum(row[k] for row in rows) / len(rows), 3) for k in ("hit1", "hit3", "mrr")
    }
    return {"questions": len(rows), **summary, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Score policy retrieval.")
    parser.add_argument(
        "--held-out", action="store_true", help="score the held-out set (milestone 9 only)"
    )
    args = parser.parse_args()
    path = HELD_OUT if args.held_out else DEV

    def search(query: str, documents: list[str] | None, k: int) -> list[PolicyPassage]:
        return rag.search(query, documents, k)

    for filtered in (True, False):
        result = evaluate(path, search, filtered)
        label = "policy-state filter" if filtered else "all documents"
        print(
            f"{path.name} ({label}): {result['questions']} questions, "
            f"hit@1 {result['hit1']:.3f}, hit@3 {result['hit3']:.3f}, MRR@10 {result['mrr']:.3f}"
        )


if __name__ == "__main__":
    main()
