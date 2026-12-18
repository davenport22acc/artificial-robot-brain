import {
  AccessToken,
  RoomAgentDispatch,
  RoomConfiguration,
  TrackSource,
} from "livekit-server-sdk";

const AGENT_NAME = "robot-brain";

export type LiveKitConfig = {
  url: string;
  key: string;
  secret: string;
};

export function livekitConfig(): LiveKitConfig | null {
  const url = process.env.LIVEKIT_URL ?? "";
  const key = process.env.LIVEKIT_API_KEY ?? "";
  const secret = process.env.LIVEKIT_API_SECRET ?? "";
  if (!url.startsWith("wss://") || !key || !secret) return null;
  return { url, key, secret };
}

export async function mintSpeakerToken(config: LiveKitConfig, room: string) {
  const token = new AccessToken(config.key, config.secret, {
    identity: "speaker",
    ttl: "1h",
  });
  token.addGrant({
    roomJoin: true,
    room,
    canPublish: true,
    canSubscribe: true,
    canPublishData: true,
    canPublishSources: [TrackSource.MICROPHONE],
  });
  token.roomConfig = new RoomConfiguration({
    agents: [new RoomAgentDispatch({ agentName: AGENT_NAME })],
  });
  return token.toJwt();
}
