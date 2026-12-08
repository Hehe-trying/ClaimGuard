import itertools
from typing import Any

import numpy as np
import pytest

from claimguard import data, rag
from claimguard.schemas import PolicyPassage, RedFlag
from evals import rag_eval

FOOTER = "Form XYZ 01 20 (c) Example Mutual, 2020 Page {n} of 4"


def test_drop_repeated_lines_removes_footers() -> None:
    bodies = ["Towing is covered.", "Glass is covered.", "Theft is covered.", "Rental is covered."]
    pages = [f"{body}\n{FOOTER.format(n=n)}" for n, body in enumerate(bodies, start=1)]
    assert rag.drop_repeated_lines(pages) == bodies


def test_rejoin_hyphens_only_for_known_words() -> None:
    words = {"coverage", "towing"}
    assert rag.rejoin_hyphens("Cov-\nerage applies", words) == "Coverage applies"
    assert rag.rejoin_hyphens("a self-\ninsured car", words) == "a self-insured car"
    assert rag.rejoin_hyphens("NO TOW-\nING", words) == "NO TOWING"


def test_clean_documents_numbers_pages_and_skips_short_ones() -> None:
    long_page = "We will pay for direct and accidental loss to your covered auto. " * 5
    cleaned = rag.clean_documents({"doc-a": ["Cover page", long_page]})
    assert [page for page, _ in cleaned["doc-a"]] == [2]


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("Limits of Liability", True),
        ("PART D - COVERAGE FOR DAMAGE TO YOUR AUTO", True),
        ("We will pay for direct loss.", False),
        ("1. Towing and Labor", False),
        ("(o) Theft Without Forced Entry", False),
        ("Duties After an Accident or", False),
    ],
)
def test_is_heading(line: str, expected: bool) -> None:
    assert rag.is_heading(line) is expected


PAGE = """Exclusions
We do not provide coverage for loss:
1. Caused by wear and tear.
2. To a car used to carry people for a fee.
Duties After a Loss
You must report a theft to the police promptly."""


def test_split_clauses_ends_clauses_at_items_and_headings() -> None:
    clauses, last = rag.split_clauses(PAGE, heading="Earlier Heading")
    assert clauses == [
        ("Exclusions", "We do not provide coverage for loss:"),
        ("Exclusions", "1. Caused by wear and tear."),
        ("Exclusions", "2. To a car used to carry people for a fee."),
        ("Duties After a Loss", "You must report a theft to the police promptly."),
    ]
    assert last == "Duties After a Loss"


def test_pack_clauses_keeps_clauses_whole_and_headings_inline() -> None:
    clauses, _ = rag.split_clauses(PAGE, heading="")
    assert rag.pack_clauses(clauses) == [
        (
            "Exclusions",
            (
                "We do not provide coverage for loss: 1. Caused by wear and tear. "
                "2. To a car used to carry people for a fee. Duties After a Loss. "
                "You must report a theft to the police promptly."
            ),
        )
    ]


def test_pack_clauses_starts_a_new_passage_when_full() -> None:
    clause = "word " * 150
    passages = rag.pack_clauses([("Part A", clause), ("Part A", clause)])
    assert len(passages) == 2
    assert all(len(text) <= rag.MAX_CHARS for _, text in passages)


def test_split_long_keeps_a_short_clause_whole() -> None:
    assert rag.split_long("  We will   pay\nfor towing. ") == ["We will pay for towing."]


def test_split_long_windows_overlap_and_cover_everything() -> None:
    words = [f"w{i:03d}" for i in range(400)]
    pieces = rag.split_long(" ".join(words))
    assert all(len(p) <= rag.WINDOW_CHARS for p in pieces)
    for before, after in itertools.pairwise(pieces):
        assert after.split()[0] in before.split()
    assert {w for p in pieces for w in p.split()} == set(words)
    assert pieces[0].split()[0] == "w000" and pieces[-1].split()[-1] == "w399"


def test_chunk_documents_ids_and_heading_prefix() -> None:
    passages = rag.chunk_documents({"doc-a": [(7, PAGE)]}, {"doc-a": "OH"})
    assert [p.id for p in passages] == ["doc-a:p007:k00"]
    assert passages[0].text.startswith("[Exclusions] We do not provide")
    assert (passages[0].state, passages[0].page) == ("OH", 7)


def test_index_key_changes_with_the_pdfs() -> None:
    assert rag.index_key({"doc-a": "1"}) != rag.index_key({"doc-a": "2"})


TOPICS = [
    "towing and labor costs when the car breaks down",
    "theft of the car and transportation expenses",
    "glass breakage and windshield repair",
    "liability for bodily injury to others",
    "duties after an accident and reporting to police",
    "rental reimbursement while the car is repaired",
]


@pytest.fixture
def passages() -> list[PolicyPassage]:
    return [
        PolicyPassage(
            id=f"{doc}:p{page:03d}:k00",
            doc=doc,
            state=state,
            page=page,
            heading="Coverage",
            text=f"[Coverage] {topic}",
        )
        for doc, state in (("doc-oh", "OH"), ("iso-form", "ISO"))
        for page, topic in enumerate(TOPICS, start=1)
    ]


@pytest.fixture
def collection(tmp_path, passages, fake_embedder):
    client = rag.embed.chroma_client(tmp_path / "chroma")
    return rag.index_passages(passages, "key-1", client, fake_embedder)


def test_search_matches_a_numpy_cross_check(collection, passages, fake_embedder) -> None:
    query = "the car was stolen: theft and transportation"
    found = rag.search(query, None, 3, collection=collection, embedder=fake_embedder)
    vectors = np.array(fake_embedder([p.text for p in passages]))
    cosine = vectors @ np.array(fake_embedder([query])[0])
    expected = sorted(cosine, reverse=True)[:3]
    assert [p.score for p in found] == pytest.approx(expected, abs=1e-4)


def test_search_filters_by_document(collection, fake_embedder) -> None:
    found = rag.search("towing", ["iso-form"], 3, collection=collection, embedder=fake_embedder)
    assert {p.doc for p in found} == {"iso-form"}


def test_reindexing_replaces_the_collection(tmp_path, passages, fake_embedder) -> None:
    client = rag.embed.chroma_client(tmp_path / "chroma")
    rag.index_passages(passages, "key-1", client, fake_embedder)
    collection = rag.index_passages(passages[:3], "key-2", client, fake_embedder)
    assert collection.count() == 3
    assert collection.metadata["index_key"] == "key-2"


def test_rag_eval_scores_page_hits(collection, fake_embedder) -> None:
    question: dict[str, Any] = {
        "id": "x1",
        "source": "doc-oh",
        "pages": [2],
        "question": "theft of the car",
    }
    found = rag.search(
        question["question"], None, 10, collection=collection, embedder=fake_embedder
    )
    assert rag_eval.first_hit(found, question) in (1, 2)
    assert rag_eval.first_hit(found, {**question, "pages": [99]}) is None


def test_policy_query_for_a_theft_with_no_report(make_row) -> None:
    facts = data.claim_facts(
        make_row(incident_type="Vehicle Theft", collision_type=None, police_report_available="NO")
    )
    flags = [RedFlag(name="early_claim", detail="...")]
    query = rag.policy_query(facts, flags)
    assert query.startswith("theft of the car")
    assert "no police report" in query
    assert "fraud, misrepresentation and concealment" in query
