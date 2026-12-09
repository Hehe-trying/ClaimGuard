import Link from "next/link";
import { ApiError, getJson } from "@/lib/api";
import type { PendingReview } from "@/lib/types";
import { ErrorCard, firstSentence, formatTime } from "../../ui";

export const dynamic = "force-dynamic";

export default async function ReviewQueue() {
  let reviews: PendingReview[];
  try {
    reviews = await getJson<PendingReview[]>("/reviews");
  } catch (error) {
    if (error instanceof ApiError) return <ErrorCard message={error.message} />;
    throw error;
  }

  return (
    <>
      <h1>
        Pending reviews <span className="count">{reviews.length}</span>
      </h1>
      <p className="muted">
        Claims the agent sent to REVIEW. Each one stays paused until an adjuster approves it or
        escalates it to the SIU.
      </p>
      {reviews.length === 0 ? (
        <div className="card">
          No claims are waiting. Triage one from the repo root with{" "}
          <code>uv run python run.py --claim C0413</code>, or{" "}
          <code>POST /claims/C0413/triage</code> on the API.
        </div>
      ) : (
        <table className="queue">
          <thead>
            <tr>
              <th>Claim</th>
              <th>Paused</th>
              <th className="number">Fraud score</th>
              <th className="number">Model score</th>
              <th>Decided by</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {reviews.map((review) => (
              <tr key={review.thread_id}>
                <td>
                  <strong>{review.claim_id}</strong>
                  <div className="muted small">{firstSentence(review.review_payload.summary)}</div>
                </td>
                <td>{formatTime(review.paused_at)}</td>
                <td className="number">{review.fraud_score ?? "n/a"}</td>
                <td className="number">{review.model_score}</td>
                <td>{review.decided_by}</td>
                <td>
                  <Link href={`/adjuster/reviews/${review.thread_id}`}>Review</Link>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </>
  );
}
