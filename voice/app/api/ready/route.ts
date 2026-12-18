import { requireIdentity } from "../../../cursor/identity";
import { livekitConfig } from "@/lib/livekit";

export async function GET(request: Request) {
  const identity = await requireIdentity(request);
  if (identity instanceof Response) return identity;
  return Response.json(
    { configured: livekitConfig() !== null },
    { headers: { "cache-control": "private, no-store" } },
  );
}
