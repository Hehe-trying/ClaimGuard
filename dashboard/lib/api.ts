export const API_URL = process.env.CLAIMGUARD_API_URL ?? "http://127.0.0.1:8000";

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

export const UNREACHABLE = `Can't reach the ClaimGuard API at ${API_URL}. Start it from the repo root with: uv run uvicorn api.main:app`;

export async function getJson<T>(path: string): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, { cache: "no-store" });
  } catch {
    throw new ApiError(502, UNREACHABLE);
  }
  if (!response.ok) {
    throw new ApiError(response.status, detailOf(await response.json().catch(() => null)));
  }
  return (await response.json()) as T;
}

export function detailOf(body: unknown): string {
  const detail = (body as { detail?: unknown } | null)?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail.map((error: { loc?: unknown[]; msg?: string }) => {
      const field = error.loc?.at(-1);
      return field ? `${String(field)}: ${error.msg}` : String(error.msg);
    }).join("; ");
  }
  return "The API returned an error.";
}

export async function forward(path: string, request: Request): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, {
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
  return Response.json(body, { status: response.status });
}
