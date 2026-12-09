import argparse
import logging

from claimguard import service, trace


def main() -> None:
    parser = argparse.ArgumentParser(description="Triage an auto-insurance claim.")
    parser.add_argument("--claim", required=True, help="a claim id, such as C0001")
    parser.add_argument("--mode", choices=["rules", "model", "agent"], default="agent")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("claimguard").setLevel(logging.INFO)
    trace.setup_tracing()

    run = service.triage(args.claim, args.mode)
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
    if run.referral_packet:
        print("\n" + run.referral_packet)


if __name__ == "__main__":
    main()
