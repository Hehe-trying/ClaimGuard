"use client";

import Link from "next/link";
import { useState } from "react";
import type { Decision, TriageRun } from "@/lib/types";

export function DecisionForm({ threadId }: { threadId: string }) {
  const [note, setNote] = useState("");
  const [sending, setSending] = useState<Decision | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [resolved, setResolved] = useState<TriageRun | null>(null);

  async function decide(decision: Decision) {
    setSending(decision);
    setError(null);
    try {
      const response = await fetch(`/api/reviews/${encodeURIComponent(threadId)}`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ decision, note }),
      });
      const body = await response.json();
      if (response.ok) setResolved(body as TriageRun);
      else setError(body.detail);
    } catch {
      setError("Couldn't reach the dashboard server.");
    } finally {
      setSending(null);
    }
  }

  if (resolved) return <Resolved run={resolved} />;

  const blank = note.trim() === "";
  return (
    <section className="card decision">
      <h2>Your review decision</h2>
      <label htmlFor="note">Note (required): what you checked, and why you decided</label>
      <textarea
        id="note"
        rows={3}
        value={note}
        onChange={(event) => setNote(event.target.value)}
        placeholder="For example: the repair estimate matches the photos and the police report."
      />
      {error && <p className="error">{error}</p>}
      <div className="buttons">
        <button
          type="button"
          className="approve"
          disabled={blank || sending !== null}
          onClick={() => decide("APPROVE")}
        >
          {sending === "APPROVE" ? "Approving…" : "Approve"}
        </button>
        <button
          type="button"
          className="escalate"
          disabled={blank || sending !== null}
          onClick={() => decide("ESCALATE_SIU")}
        >
          {sending === "ESCALATE_SIU" ? "Escalating…" : "Escalate to SIU"}
        </button>
      </div>
    </section>
  );
}

function Resolved({ run }: { run: TriageRun }) {
  const escalated = run.resolution === "ESCALATE_SIU";
  return (
    <section className={`card decision ${escalated ? "escalated" : "approved"}`}>
      <h2>{escalated ? "Escalated to the SIU" : "Approved"}</h2>
      <p>Your note: {run.review_decision?.note}</p>
      {run.referral_packet && (
        <>
          <h3>The referral packet sent to the SIU</h3>
          <pre className="packet">{run.referral_packet}</pre>
        </>
      )}
      <p>
        <Link href="/adjuster/reviews">Back to the queue</Link>
      </p>
    </section>
  );
}
