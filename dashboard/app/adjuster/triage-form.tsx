"use client";

import { useRouter } from "next/navigation";
import { useState, type FormEvent } from "react";

export function TriageForm() {
  const router = useRouter();
  const [claimId, setClaimId] = useState("");
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function triage(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const id = claimId.trim().toUpperCase();
    setSending(true);
    setError(null);
    try {
      const response = await fetch(`/api/claims/${encodeURIComponent(id)}/triage`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: "{}",
      });
      if (response.status === 200 || response.status === 202) {
        router.push(`/adjuster/claims/${encodeURIComponent(id)}`);
        return;
      }
      const body = await response.json();
      setError(body.detail);
    } catch {
      setError("Couldn't reach the dashboard server.");
    } finally {
      setSending(false);
    }
  }

  return (
    <section className="card">
      <h2>Triage a claim by id</h2>
      <form className="buttons" onSubmit={triage}>
        <input
          aria-label="Claim id"
          value={claimId}
          onChange={(event) => setClaimId(event.target.value)}
          placeholder="C0413 or N0001"
        />
        <button type="submit" disabled={claimId.trim() === "" || sending}>
          {sending ? "Triaging…" : "Triage"}
        </button>
      </form>
      {error && <p className="error">{error}</p>}
    </section>
  );
}
