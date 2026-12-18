"use client";

import { useEffect, useRef, useState } from "react";
import { Room, RoomEvent, Track } from "livekit-client";
import { Button } from "@/components/ui/button";

type Phase = "idle" | "connecting" | "live" | "error";

export function Lobby({ viewerName }: { viewerName: string }) {
  const [phase, setPhase] = useState<Phase>("idle");
  const [detail, setDetail] = useState(
    "Set up LiveKit on the lobby server before starting a call.",
  );
  const [roomName, setRoomName] = useState<string | null>(null);
  const roomRef = useRef<Room | null>(null);

  useEffect(() => {
    let ignore = false;
    fetch("/api/ready")
      .then(async (response) => {
        if (!response.ok) return;
        const body = (await response.json()) as { configured?: boolean };
        if (ignore || !body.configured) return;
        setDetail("Start the v4 brain service and one robot-brain worker on this LiveKit project before calling.");
      })
      .catch(() => undefined);
    return () => {
      ignore = true;
    };
  }, []);

  useEffect(() => {
    return () => {
      roomRef.current?.disconnect();
    };
  }, []);

  async function start() {
    setPhase("connecting");
    setDetail("Asking for a room…");
    const response = await fetch("/api/session", { method: "POST" }).catch(() => null);
    if (!response) {
      setPhase("error");
      setDetail("Could not reach the lobby server. Check your connection and try again.");
      return;
    }
    const body = (await response.json().catch(() => null)) as {
      error?: string;
      url?: string;
      token?: string;
      room?: string;
    } | null;
    if (!response.ok || !body?.url || !body.token || !body.room) {
      setPhase("error");
      setDetail(body?.error ?? "The call could not be started.");
      return;
    }

    const room = new Room();
    room.on(RoomEvent.TrackSubscribed, (track) => {
      if (track.kind !== Track.Kind.Audio) return;
      const element = track.attach();
      element.dataset.sophieAudio = "1";
      document.body.append(element);
    });
    room.on(RoomEvent.Disconnected, () => {
      document.querySelectorAll("[data-sophie-audio]").forEach((node) => node.remove());
      setPhase("idle");
      setRoomName(null);
      setDetail("The call has ended.");
    });

    try {
      await room.connect(body.url, body.token);
      await room.localParticipant.setMicrophoneEnabled(true);
      setPhase("live");
      setRoomName(body.room);
      setDetail("Rate your distress from 0 to 10. After Sophie replies, rate it again or say “skip”.");
      roomRef.current = room;
    } catch (error) {
      room.disconnect();
      setPhase("error");
      setDetail(error instanceof Error ? error.message : "The microphone call failed.");
    }
  }

  function leave() {
    roomRef.current?.disconnect();
    roomRef.current = null;
    setPhase("idle");
    setRoomName(null);
  }

  return (
    <main className="mx-auto flex min-h-full w-full max-w-lg flex-col justify-center gap-8 px-6 py-16">
      <div className="space-y-3">
        <p className="text-sm text-muted-foreground">Artificial robot brain</p>
        <h1 className="text-4xl font-semibold tracking-tight">Sophie</h1>
        <p className="text-base leading-7 text-muted-foreground">
          Sophie speaks for the simulated robot. Tell her how distressed you feel from 0 to 10.
          After her reply, give a second rating or skip it. You can stop at any time.
        </p>
      </div>
      <div className="rounded-xl border bg-card p-5 text-card-foreground">
        <p className="text-sm leading-6">{detail}</p>
        {roomName ? (
          <p className="mt-3 font-mono text-xs text-muted-foreground">Room {roomName}</p>
        ) : null}
        {viewerName ? (
          <p className="mt-3 text-xs text-muted-foreground">Signed in as {viewerName}</p>
        ) : null}
      </div>
      <div className="flex flex-col gap-3 sm:flex-row">
        {phase === "live" ? (
          <Button size="lg" variant="outline" onClick={leave}>
            Leave the call
          </Button>
        ) : (
          <Button size="lg" onClick={start} disabled={phase === "connecting"}>
            {phase === "connecting" ? "Connecting…" : "Start the call"}
          </Button>
        )}
      </div>
      <p className="text-xs leading-5 text-muted-foreground">
        One conversation at a time. LiveKit and Mazed receive your microphone audio.
        The brain uses the ratings you say aloud.
      </p>
    </main>
  );
}
