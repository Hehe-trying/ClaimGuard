from claimguard import data, evidence, prompt, red_flags
from claimguard.schemas import Provenance, TriageResult


def blocks_for(row, passages, similar_claims):
    facts = data.claim_facts(row)
    return evidence.build_evidence(
        facts, red_flags.find_red_flags(facts), 62, passages, similar_claims
    )


def result(**overrides) -> TriageResult:
    values = {
        "claim_id": "C0123",
        "run_id": "run-1",
        "mode": "agent",
        "triage_outcome": "ESCALATE_SIU",
        "decided_by": "agent",
        "fraud_score": 78,
        "model_score": 62,
        "llm_score": 78,
        "reasons": ["Major damage with no police report [test-in-doc:p004:k01]."],
        "cited_passage_ids": ["test-in-doc:p004:k01"],
        "dropped_citation_ids": [],
        "coverage_notes": ["The insured must report the loss promptly."],
        "fallback": False,
        "provenance": Provenance(
            model="m",
            prompt_version=prompt.PROMPT_VERSION,
            thresholds_version="1",
            data_sha256="0" * 64,
        ),
    }
    return TriageResult.model_validate({**values, **overrides})


def test_blocks_come_in_the_fixed_order(make_row, passages, similar_claims) -> None:
    blocks = blocks_for(make_row(), passages, similar_claims)
    assert [b.source for b in blocks] == list(evidence.TITLES)
    assert blocks[2].score == 62
    assert blocks[4].summary.startswith("3 of 5 similar past claims had fraud reported")


def test_an_early_exit_leaves_out_what_was_not_fetched(make_row) -> None:
    facts = data.claim_facts(make_row())
    blocks = evidence.build_evidence(facts, [], 20)
    assert [b.source for b in blocks] == ["claim_facts", "red_flags", "model_score"]
    assert blocks[1].summary == "No red flags fired."


def test_prompt_holds_the_passage_ids_and_no_excluded_value(
    make_row, excluded_values, passages, similar_claims
) -> None:
    messages = prompt.messages(blocks_for(make_row(), passages, similar_claims))
    text = "\n".join(m["content"] for m in messages)
    assert "[test-in-doc:p004:k01]" in text and "major_damage:" in text
    for value in excluded_values:
        assert value not in text, f"excluded value {value!r} leaked into the prompt"


def test_a_retry_feeds_back_the_error(make_row, passages, similar_claims) -> None:
    blocks = blocks_for(make_row(), passages, similar_claims)
    first = prompt.messages(blocks)
    retry = prompt.messages(blocks, last_error="fraud_score: must be at most 100")
    assert first[0] == retry[0]
    assert "must be at most 100" in retry[1]["content"]
    assert "must be at most 100" not in first[1]["content"]


def test_prompt_version_is_a_short_stable_hash() -> None:
    assert len(prompt.PROMPT_VERSION) == 12
    assert int(prompt.PROMPT_VERSION, 16) >= 0


def test_review_payload_puts_the_assessment_last(make_row, passages, similar_claims) -> None:
    payload = evidence.review_payload(
        "C0123", blocks_for(make_row(), passages, similar_claims), result()
    )
    assert list(payload) == ["claim_id", "summary", "evidence", "assessment"]


def test_referral_packet_lists_reasons_cited_passages_and_gaps(
    make_row, passages, similar_claims
) -> None:
    packet = evidence.referral_packet(
        "C0123", blocks_for(make_row(), passages, similar_claims), result()
    )
    assert packet.startswith("# SIU referral: claim C0123")
    assert "[test-in-doc:p004:k01] Duties After A Loss (test-in-doc, page 4)" in packet
    assert "test-iso-doc:p009:k02" not in packet
    assert "The insured must report the loss promptly." in packet
    assert "- The claimant's prior claims" in packet
