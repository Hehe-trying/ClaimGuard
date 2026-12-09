import { forward } from "@/lib/api";

export async function POST(
  request: Request,
  { params }: { params: Promise<{ threadId: string }> },
) {
  const { threadId } = await params;
  return forward(`/reviews/${encodeURIComponent(threadId)}`, request);
}
