from typing import Any

from claimguard import classifier, data
from claimguard.schemas import (
    ClaimFacts,
    EvidenceBlock,
    PolicyPassage,
    RedFlag,
    ReviewDecision,
    SimilarClaim,
    TriageResult,
)

NOT_AVAILABLE = [
    "the claimant's prior claims",
    "statements from the people involved",
    "photos and repair estimates",
    "when the claim was reported",
]

TITLES = {
    "claim_facts": "Claim facts",
    "red_flags": "Red flags",
    "model_score": "Model score",
    "policy_passages": "Policy passages",
    "similar_claims": "Similar past claims",
}


def facts_block(facts: ClaimFacts) -> EvidenceBlock:
    return EvidenceBlock(
        source="claim_facts",
        summary=data.build_narrative(facts),
        signals=[],
        items=[facts.model_dump(mode="json")],
    )


def red_flags_block(red_flags: list[RedFlag]) -> EvidenceBlock:
    count = len(red_flags)
    summary = (
        f"{count} red flag{'s' if count != 1 else ''} fired. They indicate a need for scrutiny, "
        "not fraud."
        if red_flags
        else "No red flags fired."
    )
    return EvidenceBlock(
        source="red_flags",
        summary=summary,
        signals=[f"{flag.name}: {flag.detail}" for flag in red_flags],
        items=[flag.model_dump() for flag in red_flags],
    )


def model_score_block(model_score: int) -> EvidenceBlock:
    inputs = ", ".join(
        name.replace("_", " ") for name in classifier.CATEGORIES + classifier.NUMBERS
    )
    return EvidenceBlock(
        source="model_score",
        summary=(
            f"{model_score} out of 100: a logistic-regression classifier's estimate that a "
            f"claim like this is fraud, from {inputs}."
        ),
        signals=[],
        score=model_score,
    )


def policy_block(passages: list[PolicyPassage]) -> EvidenceBlock:
    return EvidenceBlock(
        source="policy_passages",
        summary=(
            f"{len(passages)} passages from the policy that governs this claim and the ISO "
            "standard form. Cite a passage by its id in square brackets."
        ),
        signals=[f"[{p.id}] {p.text}" for p in passages],
        items=[p.model_dump() for p in passages],
    )


def similar_block(similar: list[SimilarClaim]) -> EvidenceBlock:
    fraud = sum(s.fraud_reported for s in similar)
    return EvidenceBlock(
        source="similar_claims",
        summary=(
            f"{fraud} of {len(similar)} similar past claims had fraud reported. They share this "
            "claim's severity, so their outcomes mostly restate it."
        ),
        signals=[
            f"{s.claim_id}: {s.situation}; ${s.total_claim_amount:,}; "
            f"{'fraud reported' if s.fraud_reported else 'no fraud reported'}"
            for s in similar
        ],
        score=round(fraud / len(similar), 2) if similar else None,
        items=[s.model_dump() for s in similar],
    )


def build_evidence(
    facts: ClaimFacts,
    red_flags: list[RedFlag],
    model_score: int,
    passages: list[PolicyPassage] | None = None,
    similar: list[SimilarClaim] | None = None,
) -> list[EvidenceBlock]:
    blocks = [facts_block(facts), red_flags_block(red_flags), model_score_block(model_score)]
    if passages is not None:
        blocks.append(policy_block(passages))
    if similar is not None:
        blocks.append(similar_block(similar))
    return blocks


def render_prompt(blocks: list[EvidenceBlock]) -> str:
    sections = ["Assess this claim. The evidence follows, one section per source."]
    for block in blocks:
        lines = [f"## {TITLES[block.source]}", block.summary]
        lines += [f"- {signal}" for signal in block.signals]
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def review_payload(
    claim_id: str, blocks: list[EvidenceBlock], result: TriageResult
) -> dict[str, Any]:
    return {
        "claim_id": claim_id,
        "summary": blocks[0].summary,
        "evidence": [block.model_dump() for block in blocks],
        "assessment": result.model_dump(),
    }


def referral_packet(
    claim_id: str,
    blocks: list[EvidenceBlock],
    result: TriageResult,
    review: ReviewDecision | None = None,
) -> str:
    by_source = {block.source: block for block in blocks}
    cited = [p for p in by_source["policy_passages"].items if p["id"] in result.cited_passage_ids]
    prov = result.provenance
    escalated_by = (
        f"Escalated by the adjuster from REVIEW. Adjuster's note: {review.note}"
        if review
        else "Escalated by triage."
    )
    lines = [
        f"# SIU referral: claim {claim_id}",
        "",
        escalated_by,
        f"Fraud score {result.fraud_score} (model score {result.model_score}).",
        f"Prompt {prov.prompt_version}, thresholds v{prov.thresholds_version}, model {prov.model}.",
        "",
        "## The claim",
        by_source["claim_facts"].summary,
        "",
        "## Why it was referred",
        *[f"- {reason}" for reason in result.reasons],
        "",
        "## Red flags",
        *([f"- {s}" for s in by_source["red_flags"].signals] or ["- None fired."]),
        "",
        "## Policy passages cited",
        *(
            [f"- [{p['id']}] {p['heading']} ({p['doc']}, page {p['page']})" for p in cited]
            or ["- None."]
        ),
        "",
        "## Coverage notes",
        *([f"- {note}" for note in result.coverage_notes] or ["- None."]),
        "",
        "## Similar past claims",
        *([f"- {s}" for s in by_source["similar_claims"].signals] or ["- None."]),
        "",
        "## Not available to the agent",
        *[f"- {item.capitalize()}" for item in NOT_AVAILABLE],
    ]
    return "\n".join(lines)
