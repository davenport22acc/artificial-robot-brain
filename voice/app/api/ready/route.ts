import { requireIdentity } from "../../../cursor/identity";
import { livekitConfig } from "@/lib/livekit";
import { refuseSimulatedViewer } from "@/lib/requests";

export async function GET(request: Request) {
  const identity = await requireIdentity(request);
  if (identity instanceof Response) return identity;
  const blocked = refuseSimulatedViewer(request, identity.simulated);
  if (blocked) return blocked;
  return Response.json(
    { configured: livekitConfig() !== null },
    { headers: { "cache-control": "private, no-store" } },
  );
}
