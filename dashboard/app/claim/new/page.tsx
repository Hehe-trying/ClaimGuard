import { ApiError, getJson } from "@/lib/api";
import type { FormOptions } from "@/lib/types";
import { ErrorCard } from "../../ui";
import { ClaimForm } from "./claim-form";

export const dynamic = "force-dynamic";

export default async function NewClaimPage() {
  let options: FormOptions;
  try {
    options = await getJson<FormOptions>("/claims/form-options");
  } catch (error) {
    if (error instanceof ApiError) return <ErrorCard message={error.message} />;
    throw error;
  }

  return (
    <>
      <h1>File a claim</h1>
      <p className="muted">
        File a claim for one auto incident. You&apos;ll get a claim id to track it.
      </p>
      <ClaimForm options={options} />
    </>
  );
}
