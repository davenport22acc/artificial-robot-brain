export function refuseCrossSite(request: Request): Response | null {
  const site = request.headers.get("sec-fetch-site");
  if (site === null) {
    const origin = request.headers.get("origin");
    if (origin === null || origin === "null") {
      return Response.json({ error: "Cross-site request refused" }, { status: 403 });
    }
    return null;
  }
  if (site !== "same-origin" && site !== "none") {
    return Response.json({ error: "Cross-site request refused" }, { status: 403 });
  }
  return null;
}

const recent = new Map<string, number[]>();
const WINDOW_MS = 10 * 60 * 1000;
const MAX_CALLS = 4;

export function tooManySessions(caller: string): boolean {
  const now = Date.now();
  const stamps = (recent.get(caller) ?? []).filter((at) => now - at < WINDOW_MS);
  if (stamps.length >= MAX_CALLS) {
    recent.set(caller, stamps);
    return true;
  }
  stamps.push(now);
  recent.set(caller, stamps);
  return false;
}
