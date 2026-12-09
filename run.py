import argparse
import logging

from claimguard import config, service, trace
from claimguard.schemas import ReviewDecision, TriageRun


def print_run(run: TriageRun) -> None:
    r = run.result
    print(f"\nclaim {r.claim_id} ({r.mode} mode): {r.triage_outcome}, decided by {r.decided_by}")
    print(f"fraud score {r.fraud_score} | model score {r.model_score} | LLM score {r.llm_score}")
    print("reasons:")
    for reason in r.reasons:
        print(f"  - {reason}")
    print(f"cited passages: {', '.join(r.cited_passage_ids) or 'none'}")
    if r.dropped_citation_ids:
        print(f"dropped citations: {', '.join(r.dropped_citation_ids)}")
    for note in r.coverage_notes:
        print(f"coverage note: {note}")
    for call in run.llm_calls:
        print(
            f"LLM call {call['attempt']}: {call['input_tokens']} in, {call['output_tokens']} out, "
            f"{call['latency_ms']} ms, cache hit {call['cache_hit']}, error {call['error']}"
        )
    print(f"run {r.run_id} | thread {run.thread_id} | prompt {r.provenance.prompt_version}")
    if run.pending_review:
        print(
            "\nPaused for an adjuster. Resume with:\n"
            f'  uv run python run.py --resume {run.thread_id} --decision approve --note "..."'
        )
    else:
        print(f"resolution: {run.resolution}")
    if run.review_decision:
        d = run.review_decision
        print(
            f"review decision: {d['decision']} ({d['note']}); "
            f"agrees with the assessment: {d['agrees_with_assessment']}"
        )
    if run.referral_packet:
        print("\n" + run.referral_packet)


def main() -> None:
    parser = argparse.ArgumentParser(description="Triage auto-insurance claims.")
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--claim", help="triage a claim id, such as C0001")
    command.add_argument("--list-pending", action="store_true", help="list pending reviews")
    command.add_argument("--resume", metavar="THREAD_ID", help="resume a pending review")
    command.add_argument(
        "--backfill-records", action="store_true", help="copy checkpointed runs into the records db"
    )
    parser.add_argument("--mode", choices=["rules", "model", "agent"], default="agent")
    parser.add_argument("--decision", choices=["approve", "escalate_siu"])
    parser.add_argument("--note", help="the adjuster's reason for the decision (required)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("claimguard").setLevel(logging.INFO)
    trace.setup_tracing()

    if args.claim:
        print_run(service.triage(args.claim, args.mode, records=service.default_records()))
    elif args.backfill_records:
        count = service.backfill_records(service.default_records())
        print(f"copied {count} runs into {config.RECORDS_DB}")
    elif args.list_pending:
        reviews = service.list_pending_reviews()
        print(f"{len(reviews)} pending review(s)")
        for review in reviews:
            print(
                f"  {review.thread_id}  {review.claim_id}  paused {review.paused_at[:19]}  "
                f"decided by {review.decided_by}  fraud score {review.fraud_score}  "
                f"model score {review.model_score}"
            )
    else:
        if not (args.decision and args.note):
            parser.error("--resume needs --decision and --note")
        decision = ReviewDecision(decision=args.decision.upper(), note=args.note)
        try:
            print_run(
                service.resume_review(args.resume, decision, records=service.default_records())
            )
        except (service.ReviewNotFound, service.ReviewConflict) as error:
            parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
