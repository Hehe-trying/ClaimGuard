import logging
import operator
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, TypedDict

import openai
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Checkpointer, interrupt

from claimguard import (
    classifier,
    config,
    data,
    evidence,
    guardrails,
    llm,
    prompt,
    rag,
    red_flags,
    similar,
    trace,
)
from claimguard.schemas import (
    Assessment,
    ClaimFacts,
    EvidenceBlock,
    PolicyPassage,
    Provenance,
    RedFlag,
    ReviewDecision,
    SimilarClaim,
    TriageResult,
)
from claimguard.trace import traced

log = logging.getLogger(__name__)

MAX_RETRIES = 2


class ClaimState(TypedDict, total=False):
    run_id: str
    claim_id: str
    mode: str
    policy_state: str
    facts: dict[str, Any]
    red_flags: list[dict[str, Any]]
    model_score: int
    integrity_problems: list[str]
    policy_passages: list[dict[str, Any]]
    similar_claims: list[dict[str, Any]]
    attempts: int
    last_error: str | None
    assessment: dict[str, Any] | None
    fallback: bool
    llm_calls: Annotated[list[dict[str, Any]], operator.add]
    result: dict[str, Any]
    review_status: str
    review_decision: dict[str, Any]
    referral_packet: str


def retrieve_policy_passages(
    facts: ClaimFacts, flags: list[RedFlag], policy_state: str
) -> list[PolicyPassage]:
    return rag.retrieve(rag.policy_query(facts, flags), policy_state, k=3)


def _train_sha256() -> str:
    return data.sha256_file(config.TRAIN_CSV)


@dataclass
class Deps:
    model_score: Callable[[ClaimFacts], int] = classifier.model_score
    retrieve: Callable[[ClaimFacts, list[RedFlag], str], list[PolicyPassage]] = (
        retrieve_policy_passages
    )
    find_similar: Callable[[ClaimFacts, str], list[SimilarClaim]] = similar.find_similar
    complete: Callable[[list[dict[str, str]], type[Assessment]], llm.Completion[Assessment]] = (
        llm.complete
    )
    data_sha256: str = field(default_factory=_train_sha256)


def evidence_blocks(state: ClaimState) -> list[EvidenceBlock]:
    passages = state.get("policy_passages")
    similar_claims = state.get("similar_claims")
    return evidence.build_evidence(
        ClaimFacts.model_validate(state["facts"]),
        [RedFlag.model_validate(f) for f in state["red_flags"]],
        state["model_score"],
        [PolicyPassage.model_validate(p) for p in passages] if passages is not None else None,
        [SimilarClaim.model_validate(s) for s in similar_claims]
        if similar_claims is not None
        else None,
    )


def route(state: ClaimState) -> Literal["referral", "queue_review", "__end__"]:
    outcome = state["result"]["triage_outcome"]
    if outcome == "ESCALATE_SIU":
        return "referral"
    if outcome == "REVIEW":
        return "queue_review"
    return "__end__"


def after_review(state: ClaimState) -> Literal["referral", "__end__"]:
    if state["review_decision"]["decision"] == "ESCALATE_SIU":
        return "referral"
    return "__end__"


def after_red_flags(state: ClaimState) -> Literal["retrieve_policy", "queue_review", "__end__"]:
    result = state.get("result")
    if result is None:
        return "retrieve_policy"
    return "queue_review" if result["triage_outcome"] == "REVIEW" else "__end__"


def after_assess(state: ClaimState) -> Literal["guardrails", "assess"]:
    if state.get("assessment") is not None or state.get("fallback"):
        return "guardrails"
    return "assess"


def build_graph(checkpointer: Checkpointer, deps: Deps | None = None) -> CompiledStateGraph:
    deps = deps or Deps()

    def make_result(state: ClaimState, model: str | None = None, **fields: Any) -> dict:
        provenance = Provenance(
            model=model,
            prompt_version=prompt.PROMPT_VERSION,
            thresholds_version=config.THRESHOLDS_VERSION,
            data_sha256=deps.data_sha256,
        )
        defaults: dict[str, Any] = {
            "llm_score": None,
            "cited_passage_ids": [],
            "dropped_citation_ids": [],
            "coverage_notes": [],
            "fallback": False,
        }
        return TriageResult.model_validate(
            {
                "claim_id": state["claim_id"],
                "run_id": state["run_id"],
                "mode": state["mode"],
                "model_score": state["model_score"],
                "provenance": provenance,
                **defaults,
                **fields,
            }
        ).model_dump()

    def early_result(state: ClaimState, facts: ClaimFacts, flags: list[RedFlag]) -> dict | None:
        score, problems = state["model_score"], state["integrity_problems"]
        if problems:
            return make_result(
                state,
                triage_outcome="REVIEW",
                decided_by="integrity_check",
                fraud_score=None,
                reasons=[f"Integrity check failed: {p}." for p in problems],
            )
        if red_flags.is_fast_track(facts, flags, score):
            return make_result(
                state,
                triage_outcome="APPROVE",
                decided_by="fast_track",
                fraud_score=score,
                reasons=[f"Trivial damage, no red flags and a model score of {score}."],
            )
        if state["mode"] == "rules":
            return make_result(
                state,
                triage_outcome="REVIEW" if flags else "APPROVE",
                decided_by="rules",
                fraud_score=None,
                reasons=[flag.detail for flag in flags] or ["No red flags fired."],
            )
        if state["mode"] == "model":
            outcome = guardrails.outcome_from_score(score, llm_assessed=False)
            return make_result(
                state,
                triage_outcome=outcome,
                decided_by="model",
                fraud_score=score,
                reasons=[f"The model score of {score} puts the claim in the {outcome} band."],
            )
        return None

    @traced("red_flags")
    def check_red_flags(state: ClaimState) -> dict[str, Any]:
        facts = ClaimFacts.model_validate(state["facts"])
        flags = red_flags.find_red_flags(facts)
        update: dict[str, Any] = {
            "red_flags": [flag.model_dump() for flag in flags],
            "model_score": deps.model_score(facts),
            "integrity_problems": red_flags.integrity_problems(facts),
        }
        result = early_result({**state, **update}, facts, flags)  # type: ignore[typeddict-item]
        if result is not None:
            update["result"] = result
        return update

    @traced("retrieve_policy")
    def retrieve_policy(state: ClaimState) -> dict[str, Any]:
        facts = ClaimFacts.model_validate(state["facts"])
        flags = [RedFlag.model_validate(f) for f in state["red_flags"]]
        passages = deps.retrieve(facts, flags, state["policy_state"])
        return {"policy_passages": [p.model_dump() for p in passages]}

    @traced("similar_claims")
    def similar_claims(state: ClaimState) -> dict[str, Any]:
        facts = ClaimFacts.model_validate(state["facts"])
        found = deps.find_similar(facts, state["claim_id"])
        return {"similar_claims": [s.model_dump() for s in found]}

    @traced("assess")
    def assess(state: ClaimState) -> dict[str, Any]:
        attempts = state.get("attempts", 0) + 1
        messages = prompt.messages(evidence_blocks(state), state.get("last_error"))
        call: dict[str, Any] = {"attempt": attempts, "cache_hit": False}
        last_error = None
        try:
            completion = deps.complete(messages, Assessment)
        except llm.InvalidReply as error:
            last_error = error.error[:500]
            call |= {"model": error.model, "input_tokens": error.usage.input_tokens}
            call |= {"output_tokens": error.usage.output_tokens, "latency_ms": error.latency_ms}
            call |= {"error": last_error, "error_type": "invalid_reply"}
        except openai.APIError as error:
            call |= {"model": "", "input_tokens": 0, "output_tokens": 0, "latency_ms": 0}
            call["error"] = f"{type(error).__name__}: {error}"[:500]
            call["error_type"] = "api_error"
        else:
            call |= {
                "model": completion.model,
                "input_tokens": completion.usage.input_tokens,
                "output_tokens": completion.usage.output_tokens,
                "latency_ms": completion.latency_ms,
                "cache_hit": completion.cache_hit,
                "error": None,
                "error_type": None,
            }
            return {
                "attempts": attempts,
                "last_error": None,
                "assessment": completion.value.model_dump(),
                "llm_calls": [call],
            }
        fallback = attempts > MAX_RETRIES
        if fallback:
            log.warning(
                "claim %s: assessment failed %d times, so it goes to REVIEW",
                state["claim_id"],
                attempts,
            )
        else:
            log.warning(
                "claim %s: assessment attempt %d failed, retrying: %s",
                state["claim_id"],
                attempts,
                call["error"],
            )
        return {
            "attempts": attempts,
            "last_error": last_error,
            "assessment": None,
            "fallback": fallback,
            "llm_calls": [call],
        }

    @traced("guardrails")
    def apply_guardrails(state: ClaimState) -> dict[str, Any]:
        calls = state.get("llm_calls", [])
        model = next((c["model"] for c in reversed(calls) if c["model"]), None)
        if state.get("fallback"):
            return {
                "result": make_result(
                    state,
                    model,
                    triage_outcome="REVIEW",
                    decided_by="fallback",
                    fraud_score=None,
                    reasons=[
                        (
                            f"The LLM assessment failed {len(calls)} times, so an adjuster "
                            f"reviews the claim. Last error: {calls[-1]['error']}"
                        )
                    ],
                    fallback=True,
                )
            }
        assessment = Assessment.model_validate(state["assessment"])
        retrieved = [p["id"] for p in state["policy_passages"]]
        score, outcome, kept, dropped = guardrails.apply(
            assessment, state["model_score"], retrieved
        )
        return {
            "result": make_result(
                state,
                model,
                triage_outcome=outcome,
                decided_by="agent",
                fraud_score=score,
                llm_score=assessment.fraud_score,
                reasons=assessment.reasons,
                cited_passage_ids=kept,
                dropped_citation_ids=dropped,
                coverage_notes=assessment.coverage_notes,
            )
        }

    @traced("queue_review")
    def queue_review(state: ClaimState) -> dict[str, Any]:
        return {"review_status": "pending"}

    def human_review(state: ClaimState) -> dict[str, Any]:
        result = TriageResult.model_validate(state["result"])
        payload = evidence.review_payload(state["claim_id"], evidence_blocks(state), result)
        answer = interrupt(payload)
        start = time.perf_counter()
        decision = ReviewDecision.model_validate(answer)
        proposed = (state.get("assessment") or {}).get("proposed_outcome")
        agrees = None if proposed in (None, "REVIEW") else decision.decision == proposed
        update = {
            "review_status": "resolved",
            "review_decision": {**decision.model_dump(), "agrees_with_assessment": agrees},
        }
        trace.write_line(dict(state), "human_review", update, start)
        return update

    @traced("referral")
    def referral(state: ClaimState) -> dict[str, Any]:
        result = TriageResult.model_validate(state["result"])
        review = state.get("review_decision")
        packet = evidence.referral_packet(
            state["claim_id"],
            evidence_blocks(state),
            result,
            ReviewDecision.model_validate({"decision": review["decision"], "note": review["note"]})
            if review
            else None,
        )
        return {"referral_packet": packet}

    graph = StateGraph(ClaimState)
    graph.add_node("red_flags", check_red_flags)
    graph.add_node("retrieve_policy", retrieve_policy)
    graph.add_node("similar_claims", similar_claims)
    graph.add_node("assess", assess)
    graph.add_node("guardrails", apply_guardrails)
    graph.add_node("queue_review", queue_review)
    graph.add_node("human_review", human_review)
    graph.add_node("referral", referral)

    graph.add_edge(START, "red_flags")
    graph.add_conditional_edges("red_flags", after_red_flags)
    graph.add_edge("retrieve_policy", "similar_claims")
    graph.add_edge("similar_claims", "assess")
    graph.add_conditional_edges("assess", after_assess)
    graph.add_conditional_edges("guardrails", route)
    graph.add_edge("queue_review", "human_review")
    graph.add_conditional_edges("human_review", after_review)
    graph.add_edge("referral", END)
    return graph.compile(checkpointer=checkpointer)
