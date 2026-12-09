import Link from "next/link";
import type { Outcome, RunRecord } from "@/lib/types";

export function OutcomeBadge({ outcome }: { outcome: Outcome }) {
  return <span className={`badge ${outcome.toLowerCase()}`}>{outcome}</span>;
}

export function StatusBadge({ status }: { status: string }) {
  return <span className={`status ${status}`}>{status}</span>;
}

export function decider(run: RunRecord): string {
  return run.review_decision ? "adjuster" : run.decided_by;
}

export function ErrorCard({ message }: { message: string }) {
  return (
    <div className="card error-card">
      <p>{message}</p>
      <p>
        <Link href="/">Back to the start</Link>
      </p>
    </div>
  );
}

const money = new Intl.NumberFormat("en-US", {
  style: "currency",
  currency: "USD",
  maximumFractionDigits: 0,
});

export function formatMoney(amount: number): string {
  return money.format(amount);
}

export function formatTime(iso: string): string {
  return new Date(iso).toLocaleString("en-GB", { dateStyle: "medium", timeStyle: "short" });
}

export function firstSentence(summary: string): string {
  const end = summary.indexOf(". ");
  return end === -1 ? summary : summary.slice(0, end + 1);
}
