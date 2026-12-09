import { redirect } from "next/navigation";
import { LookupForm } from "./lookup-form";

export default async function TrackClaim({
  searchParams,
}: {
  searchParams: Promise<Record<string, string | string[] | undefined>>;
}) {
  const raw = await searchParams;
  const value = raw.id;
  const id = ((Array.isArray(value) ? value[0] : value) ?? "").trim();
  if (id !== "") redirect(`/claim/${encodeURIComponent(id.toUpperCase())}`);

  return (
    <>
      <h1>Track a claim</h1>
      <p className="muted">Enter the claim id you were given when you filed.</p>
      <LookupForm />
    </>
  );
}
