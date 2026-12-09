import { API_URL, UNREACHABLE, detailOf } from "@/lib/api";

export async function POST(
  request: Request,
  { params }: { params: Promise<{ threadId: string }> },
) {
  const { threadId } = await params;
  let response: Response;
  try {
    response = await fetch(`${API_URL}/reviews/${encodeURIComponent(threadId)}`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: await request.text(),
      cache: "no-store",
    });
  } catch {
    return Response.json({ detail: UNREACHABLE }, { status: 502 });
  }
  const body = await response.json().catch(() => null);
  if (!response.ok) return Response.json({ detail: detailOf(body) }, { status: response.status });
  return Response.json(body);
}
