import { requireIdentity } from "../../../cursor/identity";
import { livekitConfig, mintSpeakerToken } from "@/lib/livekit";
import { refuseCrossSite, refuseSimulatedViewer, tooManySessions } from "@/lib/requests";

export async function POST(request: Request) {
  const blocked = refuseCrossSite(request);
  if (blocked) return blocked;

  const identity = await requireIdentity(request);
  if (identity instanceof Response) return identity;
  const denied = refuseSimulatedViewer(request, identity.simulated);
  if (denied) return denied;
  if (identity.stage === "preview") {
    return Response.json(
      { error: "This preview does not place a live call. Open the published app to talk to Sophie." },
      { status: 403, headers: { "cache-control": "private, no-store" } },
    );
  }

  const config = livekitConfig();
  if (!config) {
    return Response.json(
      {
        configured: false,
        error: "LiveKit is not configured on this host, so this page cannot place a call.",
      },
      { status: 503, headers: { "cache-control": "private, no-store" } },
    );
  }

  if (tooManySessions(identity.sub)) {
    return Response.json(
      { error: "Too many calls from this viewer. Wait a few minutes and try again." },
      { status: 429, headers: { "cache-control": "private, no-store" } },
    );
  }

  const room = `brain-${crypto.randomUUID().replaceAll("-", "").slice(0, 16)}`;
  const token = await mintSpeakerToken(config, room);
  return Response.json(
    { configured: true, url: config.url, token, room },
    { headers: { "cache-control": "private, no-store" } },
  );
}
