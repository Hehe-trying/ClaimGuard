import logging

import pytest

from claimguard import guardrails
from claimguard.schemas import Assessment


def assessment(score: int, proposed: str = "REVIEW", cited: list[str] | None = None) -> Assessment:
    return Assessment.model_validate(
        {
            "proposed_outcome": proposed,
            "fraud_score": score,
            "reasons": ["A reason."],
            "cited_passage_ids": cited or [],
            "coverage_notes": [],
        }
    )


@pytest.mark.parametrize(
    ("llm", "model", "expected"),
    [(10, 60, 45), (80, 20, 80), (50, 65, 50), (0, 0, 0)],
)
def test_llm_can_lower_the_model_score_by_at_most_15(llm: int, model: int, expected: int) -> None:
    assert guardrails.fraud_score(llm, model) == expected


@pytest.mark.parametrize(
    ("score", "expected"),
    [(0, "APPROVE"), (34, "APPROVE"), (35, "REVIEW"), (69, "REVIEW"), (70, "ESCALATE_SIU")],
)
def test_bands(score: int, expected: str) -> None:
    assert guardrails.outcome_from_score(score, llm_assessed=True) == expected


def test_without_the_llm_the_top_band_is_review() -> None:
    assert guardrails.outcome_from_score(100, llm_assessed=False) == "REVIEW"
    assert guardrails.outcome_from_score(20, llm_assessed=False) == "APPROVE"


def test_uncited_ids_are_dropped_and_logged(caplog) -> None:
    with caplog.at_level(logging.WARNING):
        kept, dropped = guardrails.check_citations(["a", "x", "a", "b"], ["a", "b", "c"])
    assert (kept, dropped) == (["a", "b"], ["x"])
    assert "'x'" in caplog.text


def test_apply_recomputes_the_outcome_from_the_bounded_score(caplog) -> None:
    with caplog.at_level(logging.INFO):
        score, outcome, kept, dropped = guardrails.apply(
            assessment(10, proposed="APPROVE", cited=["p1", "made-up"]), 60, ["p1", "p2"]
        )
    assert (score, outcome, kept, dropped) == (45, "REVIEW", ["p1"], ["made-up"])
    assert "from the LLM's 10 to 45" in caplog.text
    assert "the LLM proposed APPROVE" in caplog.text
