import { forward } from "@/lib/api";

export async function POST(
  request: Request,
  { params }: { params: Promise<{ claimId: string }> },
) {
  const { claimId } = await params;
  return forward(`/claims/${encodeURIComponent(claimId)}/triage`, request);
}
