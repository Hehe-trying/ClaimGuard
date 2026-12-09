import Link from "next/link";
import { notFound } from "next/navigation";
import { ApiError, getJson } from "@/lib/api";
import type { ClaimRecord } from "@/lib/types";
import {
  ErrorCard,
  OutcomeBadge,
  StatusBadge,
  decider,
  formatMoney,
  formatTime,
} from "../../../ui";
import { Assessment, Evidence } from "../../reviews/[threadId]/evidence";

export const dynamic = "force-dynamic";

const MONEY_FIELDS = [
  "total_claim_amount",
  "injury_claim",
  "property_claim",
  "vehicle_claim",
  "policy_deductable",
  "policy_annual_premium",
];

function factValue(key: string, value: string | number | boolean | null): string {
  if (value === null) return "n/a";
  if (typeof value === "boolean") return value ? "yes" : "no";
  if (typeof value === "number" && MONEY_FIELDS.includes(key)) return formatMoney(value);
  return String(value);
}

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
        <h2>Claim facts</h2>
        <dl className="facts">
          {Object.entries(claim.facts).map(([key, value]) => (
            <div key={key}>
              <dt>{key.replaceAll("_", " ")}</dt>
              <dd>{factValue(key, value)}</dd>
            </div>
          ))}
        </dl>
      </section>

      <section className="card">
        <h2>Latest run</h2>
        {latestRun ? (
          <>
            <p>
              <StatusBadge status={latestRun.status} />{" "}
              <OutcomeBadge outcome={latestRun.triage_outcome} /> · resolution{" "}
              {latestRun.resolution ?? "n/a"} · decided by {decider(latestRun)}
            </p>
            {latestRun.status === "pending" && (
              <p>
                <Link href={`/adjuster/reviews/${latestRun.thread_id}`}>Decide this review</Link>
              </p>
            )}
          </>
        ) : (
          <p>This claim has no triage run yet.</p>
        )}
      </section>

      {latestRun?.review_decision && (
        <section className="card">
          <h2>Review decision</h2>
          <p>
            <strong>{latestRun.review_decision}</strong>
            {latestRun.reviewed_at && <> · {formatTime(latestRun.reviewed_at)}</>}
          </p>
          <p>{latestRun.review_note}</p>
        </section>
      )}

      {latestRun &&
        (latest && claim.review_payload ? (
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
