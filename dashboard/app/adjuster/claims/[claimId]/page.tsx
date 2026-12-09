import Link from "next/link";
import { notFound } from "next/navigation";
import { ApiError, getJson } from "@/lib/api";
import type { ClaimRecord } from "@/lib/types";
import { ErrorCard, OutcomeBadge, StatusBadge, decider, formatTime } from "../../../ui";
import { Assessment, Evidence } from "../../reviews/[threadId]/evidence";

export const dynamic = "force-dynamic";

export default async function ClaimPage({ params }: { params: Promise<{ claimId: string }> }) {
  const { claimId } = await params;
  let claim: ClaimRecord;
  try {
    claim = await getJson<ClaimRecord>(`/claims/${encodeURIComponent(claimId)}`);
  } catch (error) {
    if (error instanceof ApiError && error.status === 404) notFound();
    if (error instanceof ApiError) return <ErrorCard message={error.message} />;
    throw error;
  }
  const latest = claim.latest;
  const latestRun = claim.runs[0];
  const decision = latest?.review_decision;

  return (
    <>
      <p>
        <Link href="/adjuster">← All claims</Link>
      </p>
      <h1>Claim {claim.claim_id}</h1>
      <p className="muted">
        Source {claim.source} · policy state {claim.policy_state} · received{" "}
        {claim.received_at ? formatTime(claim.received_at) : "n/a"}
      </p>

      <section className="card">
        <h2>Latest run</h2>
        {latest && latestRun ? (
          <>
            <p>
              <StatusBadge status={latestRun.status} />{" "}
              <OutcomeBadge outcome={latest.result.triage_outcome} /> · resolution{" "}
              {latest.resolution ?? "n/a"} · decided by {decider(latestRun)}
            </p>
            {latest.pending_review && (
              <p>
                <Link href={`/adjuster/reviews/${latest.thread_id}`}>Decide this review</Link>
              </p>
            )}
          </>
        ) : (
          <p>This claim has no triage run yet.</p>
        )}
      </section>

      {decision && (
        <section className="card">
          <h2>Review decision</h2>
          <p>
            <strong>{decision.decision}</strong>
            {latestRun?.reviewed_at && <> · {formatTime(latestRun.reviewed_at)}</>}
          </p>
          <p>{decision.note}</p>
        </section>
      )}

      {latest &&
        (claim.review_payload ? (
          <>
            <Evidence
              blocks={claim.review_payload.evidence}
              cited={latest.result.cited_passage_ids}
            />
            <Assessment result={latest.result} />
          </>
        ) : (
          <p className="muted">The evidence for this run is no longer stored.</p>
        ))}

      {latest?.referral_packet && (
        <>
          <h2 className="section">Referral packet</h2>
          <pre className="packet">{latest.referral_packet}</pre>
        </>
      )}

      <h2 className="section">All runs</h2>
      <table>
        <thead>
          <tr>
            <th>Created</th>
            <th>Mode</th>
            <th>Triage outcome</th>
            <th>Decided by</th>
            <th className="number">Fraud score</th>
            <th>Status</th>
            <th>Resolution</th>
          </tr>
        </thead>
        <tbody>
          {claim.runs.map((run) => (
            <tr key={run.thread_id}>
              <td>{formatTime(run.created_at)}</td>
              <td>{run.mode}</td>
              <td>
                <OutcomeBadge outcome={run.triage_outcome} />
              </td>
              <td>{decider(run)}</td>
              <td className="number">{run.fraud_score ?? "n/a"}</td>
              <td>
                <StatusBadge status={run.status} />
              </td>
              <td>{run.resolution ?? "n/a"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  );
}
