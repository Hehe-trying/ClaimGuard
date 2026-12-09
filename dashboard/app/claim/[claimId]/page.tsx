import { notFound } from "next/navigation";
import { ApiError, getJson } from "@/lib/api";
import type { ClaimStatusView } from "@/lib/types";
import { ErrorCard, formatTime } from "../../ui";
import { LookupForm } from "../lookup-form";

export const dynamic = "force-dynamic";

const COPY: Record<ClaimStatusView["status"], string> = {
  Received: "We have your claim. It hasn't been assessed yet.",
  Approved: "Your claim is approved for payment.",
  "In review": "A claims adjuster is looking at your claim. We'll be in touch.",
};

const PILL: Record<ClaimStatusView["status"], string> = {
  Received: "received",
  Approved: "decided",
  "In review": "pending",
};

export default async function ClaimStatusPage({
  params,
}: {
  params: Promise<{ claimId: string }>;
}) {
  const { claimId } = await params;
  let view: ClaimStatusView;
  try {
    view = await getJson<ClaimStatusView>(`/claims/${encodeURIComponent(claimId)}/status`);
  } catch (error) {
    if (error instanceof ApiError) {
      if (error.status === 404) notFound();
      return <ErrorCard message={error.message} />;
    }
    throw error;
  }

  return (
    <>
      <h1>Claim {view.claim_id}</h1>
      <p className="muted">Received {formatTime(view.received_at)}</p>
      <div className="card">
        <p>
          <span className={`status large ${PILL[view.status]}`}>{view.status}</span>
        </p>
        <p>{COPY[view.status]}</p>
      </div>
      <h2 className="section">Track another claim</h2>
      <LookupForm />
    </>
  );
}
