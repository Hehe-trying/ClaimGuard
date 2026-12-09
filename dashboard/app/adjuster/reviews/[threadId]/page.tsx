import Link from "next/link";
import { notFound } from "next/navigation";
import { ApiError, getJson } from "@/lib/api";
import type { PendingReview } from "@/lib/types";
import { ErrorCard, formatTime } from "../../../ui";
import { DecisionForm } from "./decision-form";
import { Assessment, Evidence } from "./evidence";

export const dynamic = "force-dynamic";

export default async function ReviewPage({ params }: { params: Promise<{ threadId: string }> }) {
  const { threadId } = await params;
  let review: PendingReview;
  try {
    review = await getJson<PendingReview>(`/reviews/${encodeURIComponent(threadId)}`);
  } catch (error) {
    if (error instanceof ApiError && error.status === 404) notFound();
    if (error instanceof ApiError) return <ErrorCard message={error.message} />;
    throw error;
  }
  const payload = review.review_payload;

  return (
    <>
      <p>
        <Link href="/adjuster/reviews">← All pending reviews</Link>
      </p>
      <h1>Claim {review.claim_id}</h1>
      <p className="muted">
        Paused {formatTime(review.paused_at)} · thread <code>{review.thread_id}</code>
      </p>
      <Evidence blocks={payload.evidence} cited={payload.assessment.cited_passage_ids} />
      <Assessment result={payload.assessment} />
      <DecisionForm threadId={review.thread_id} />
    </>
  );
}
