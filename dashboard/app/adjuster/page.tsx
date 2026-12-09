import Link from "next/link";
import { ApiError, getJson } from "@/lib/api";
import {
  CLAIM_STATUSES,
  DECIDERS,
  RESOLUTIONS,
  SOURCES,
  type ClaimList,
  type FormOptions,
} from "@/lib/types";
import { ErrorCard, OutcomeBadge, StatusBadge, decider, formatTime } from "../ui";
import { TriageForm } from "./triage-form";

export const dynamic = "force-dynamic";

const FILTER_KEYS = [
  "status",
  "resolution",
  "decided_by",
  "severity",
  "state",
  "source",
  "q",
  "received_from",
  "received_to",
];

function Select({
  name,
  label,
  options,
  value,
}: {
  name: string;
  label: string;
  options: string[];
  value: string;
}) {
  return (
    <label>
      {label}
      <select name={name} defaultValue={value}>
        <option value="">Any</option>
        {options.map((option) => (
          <option key={option} value={option}>
            {option}
          </option>
        ))}
      </select>
    </label>
  );
}

export default async function AllClaims({
  searchParams,
}: {
  searchParams: Promise<Record<string, string | string[] | undefined>>;
}) {
  const raw = await searchParams;
  const values: Record<string, string> = {};
  const query = new URLSearchParams();
  for (const key of FILTER_KEYS) {
    const value = raw[key];
    const text = (Array.isArray(value) ? value[0] : value) ?? "";
    values[key] = text;
    if (text.trim() !== "") query.set(key, text.trim());
  }

  let list: ClaimList;
  let options: FormOptions;
  try {
    [list, options] = await Promise.all([
      getJson<ClaimList>(`/claims?${query.toString()}`),
      getJson<FormOptions>("/claims/form-options"),
    ]);
  } catch (error) {
    if (error instanceof ApiError) return <ErrorCard message={error.message} />;
    throw error;
  }

  return (
    <>
      <h1>All claims</h1>
      <p className="muted">
        Received {list.counts.received ?? 0} · Pending {list.counts.pending ?? 0} · Decided{" "}
        {list.counts.decided ?? 0}
      </p>
      <TriageForm />
      <form key={query.toString()} method="get" className="filters">
        <Select name="status" label="Status" options={CLAIM_STATUSES} value={values.status} />
        <Select
          name="resolution"
          label="Resolution"
          options={RESOLUTIONS}
          value={values.resolution}
        />
        <Select name="decided_by" label="Decided by" options={DECIDERS} value={values.decided_by} />
        <Select
          name="severity"
          label="Severity"
          options={options.incident_severity}
          value={values.severity}
        />
        <Select name="state" label="State" options={options.policy_state} value={values.state} />
        <Select name="source" label="Source" options={SOURCES} value={values.source} />
        <label>
          Search
          <input name="q" defaultValue={values.q} placeholder="Claim id" />
        </label>
        <label>
          Received from
          <input type="date" name="received_from" defaultValue={values.received_from} />
        </label>
        <label>
          Received to
          <input type="date" name="received_to" defaultValue={values.received_to} />
        </label>
        <button type="submit">Filter</button>
        <Link href="/adjuster">Clear</Link>
      </form>
      {list.claims.length === 0 ? (
        <div className="card">No claims match these filters.</div>
      ) : (
        <table className="queue">
          <thead>
            <tr>
              <th>Claim</th>
              <th>Source</th>
              <th>Severity</th>
              <th>State</th>
              <th>Status</th>
              <th>Triage outcome</th>
              <th>Resolution</th>
              <th>Decided by</th>
              <th className="number">Fraud score</th>
              <th>Last activity</th>
            </tr>
          </thead>
          <tbody>
            {list.claims.map((claim) => {
              const run = claim.latest_run;
              return (
                <tr key={claim.claim_id}>
                  <td>
                    <Link href={`/adjuster/claims/${claim.claim_id}`}>{claim.claim_id}</Link>
                  </td>
                  <td>{claim.source}</td>
                  <td>{claim.incident_severity}</td>
                  <td>{claim.policy_state}</td>
                  <td>
                    <StatusBadge status={claim.status} />
                  </td>
                  <td>{run ? <OutcomeBadge outcome={run.triage_outcome} /> : "n/a"}</td>
                  <td>{run?.resolution ?? "n/a"}</td>
                  <td>{run ? decider(run) : "n/a"}</td>
                  <td className="number">{run?.fraud_score ?? "n/a"}</td>
                  <td>{formatTime(run ? run.updated_at : claim.received_at)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}
    </>
  );
}
