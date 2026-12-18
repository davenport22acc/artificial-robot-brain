// Next may normalize a loopback URL to localhost. The browser sends the original Host.
function requestHost(request: Request) {
  return request.headers.get("host") ?? new URL(request.url).host;
}

export function refuseCrossSite(request: Request): Response | null {
  const site = request.headers.get("sec-fetch-site");
  const expected = new URL(request.url).protocol + "//" + requestHost(request);
  if ((site !== null && site !== "same-origin") || request.headers.get("origin") !== expected) {
    return Response.json({ error: "Cross-site request refused" }, { status: 403 });
  }
  return null;
}

export function refuseSimulatedViewer(request: Request, simulated: boolean): Response | null {
  if (!simulated) return null;
  const loopback = /^(127\.0\.0\.1|localhost|\[::1\])(:[0-9]+)?$/i;
  if (process.env.NODE_ENV === "development" && loopback.test(requestHost(request))) {
    return null;
  }
  return Response.json(
    { error: "Sign in to the published app or use the local development lobby." },
    { status: 403, headers: { "cache-control": "private, no-store" } },
  );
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
