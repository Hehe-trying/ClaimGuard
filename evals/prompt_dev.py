import collections
import statistics

from claimguard import config, data, service

SAMPLE_SIZE = 40


def main() -> None:
    train = data.load_split("train")
    sample = train.sample(SAMPLE_SIZE, random_state=config.SEED)
    labels = dict(zip(train["claim_id"], train[config.LABEL].eq("Y"), strict=True))
    runs = []
    for claim_id in sample["claim_id"]:
        run = service.triage(claim_id, "agent")
        runs.append(run)
        r = run.result
        print(
            f"{claim_id} {r.triage_outcome:<12} {r.decided_by:<10} fraud {r.fraud_score} "
            f"model {r.model_score} llm {r.llm_score} cited {len(r.cited_passage_ids)} "
            f"dropped {len(r.dropped_citation_ids)} calls {len(run.llm_calls)}"
        )

    assessed = [run for run in runs if run.result.decided_by == "agent"]
    calls = [call for run in runs for call in run.llm_calls]
    print(f"\nprompt {runs[0].result.provenance.prompt_version}, {len(runs)} train claims")
    print("outcomes:", dict(collections.Counter(run.result.triage_outcome for run in runs)))
    print("decided by:", dict(collections.Counter(run.result.decided_by for run in runs)))
    for outcome in ("APPROVE", "REVIEW", "ESCALATE_SIU"):
        group = [
            labels[run.result.claim_id] for run in runs if run.result.triage_outcome == outcome
        ]
        if group:
            print(f"  fraud rate in {outcome}: {sum(group)}/{len(group)}")
    print(
        f"LLM calls {len(calls)}, failed {sum(c['error'] is not None for c in calls)}, "
        f"fallbacks {sum(run.result.fallback for run in runs)}"
    )
    if assessed:
        gaps = [run.result.llm_score - run.result.model_score for run in assessed]  # type: ignore[operator]
        print(
            f"LLM score minus model score: mean {statistics.mean(gaps):+.1f}, "
            f"equal on {sum(g == 0 for g in gaps)}/{len(gaps)}, "
            f"clamped on {sum(run.result.fraud_score != run.result.llm_score for run in assessed)}"
        )
        cited = sum(len(run.result.cited_passage_ids) for run in assessed)
        dropped = sum(len(run.result.dropped_citation_ids) for run in assessed)
        print(
            f"citations kept {cited}, dropped {dropped}; claims citing nothing: "
            f"{sum(not run.result.cited_passage_ids for run in assessed)}/{len(assessed)}"
        )
        print(
            f"reasons per claim: {collections.Counter(len(run.result.reasons) for run in assessed)}"
        )
        print(
            f"tokens per call: in {statistics.mean(c['input_tokens'] for c in calls):.0f}, "
            f"out {statistics.mean(c['output_tokens'] for c in calls):.0f}"
        )


if __name__ == "__main__":
    main()
