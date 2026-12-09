import logging

from claimguard import config
from claimguard.schemas import Assessment, Outcome

log = logging.getLogger(__name__)


def fraud_score(llm_score: int, model_score: int) -> int:
    return max(llm_score, model_score - config.MODEL_SCORE_MARGIN)


def outcome_from_score(score: int, llm_assessed: bool) -> Outcome:
    if score < config.APPROVE_BELOW:
        return "APPROVE"
    if score < config.ESCALATE_FROM or not llm_assessed:
        return "REVIEW"
    return "ESCALATE_SIU"


def check_citations(cited: list[str], retrieved: list[str]) -> tuple[list[str], list[str]]:
    kept, dropped = [], []
    for passage_id in dict.fromkeys(cited):
        if passage_id in retrieved:
            kept.append(passage_id)
        else:
            dropped.append(passage_id)
            log.warning("dropped citation %r: it was not among the retrieved passages", passage_id)
    return kept, dropped


def apply(
    assessment: Assessment, model_score: int, retrieved: list[str]
) -> tuple[int, Outcome, list[str], list[str]]:
    score = fraud_score(assessment.fraud_score, model_score)
    if score != assessment.fraud_score:
        log.info(
            "fraud score raised from the LLM's %d to %d (model score %d - %d)",
            assessment.fraud_score,
            score,
            model_score,
            config.MODEL_SCORE_MARGIN,
        )
    outcome = outcome_from_score(score, llm_assessed=True)
    if outcome != assessment.proposed_outcome:
        log.info(
            "triage outcome set to %s from fraud score %d (the LLM proposed %s)",
            outcome,
            score,
            assessment.proposed_outcome,
        )
    kept, dropped = check_citations(assessment.cited_passage_ids, retrieved)
    return score, outcome, kept, dropped
