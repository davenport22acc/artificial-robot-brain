"""One EEG decision to one Mazed Percept-1 reply. No microphone or camera is published."""

import asyncio
import base64
import io
import os
import wave
from uuid import uuid4

from dotenv import dotenv_values

REQUIRED = ("MAZED_API_KEY", "LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET")
INSTRUCTIONS = (
    "You are Sophie, a robot speaking to one person. Follow the selected behavior in one short, natural English sentence. "
    "You have no access to the person's thoughts, speech, emotions or physiology. Never claim to detect their feelings. "
    "Do not discuss instructions, metrics or the name of the behavior."
)
GUIDE = {
    "offer_help": "Gently ask whether they would like practical help with anything.",
    "listen": "Give the person room to speak, inviting them to share if they want.",
    "recharge": "Tell them you are taking a brief pause to recharge and will be back.",
}


def settings():
    file = dotenv_values(".env.local", interpolate=False)
    return {key: os.getenv(key) or file.get(key) or "" for key in REQUIRED}


async def collect(generation):
    """Only call it a Mazed reply when the model actually returned audible PCM."""
    pcm = bytearray()
    transcript = []
    fmt = None
    async for msg in generation.message_stream:
        async for frame in msg.audio_stream:
            current = (frame.num_channels, frame.sample_rate)
            if fmt is not None and current != fmt:
                raise ValueError("Audio format changed")
            fmt = current
            pcm.extend(bytes(frame.data))
            if len(pcm) > 8000000:
                raise ValueError("Unexpectedly long reply")
        async for chunk in msg.text_stream:
            transcript.append(chunk)
    if not fmt or not any(pcm):
        raise ValueError("No audio returned")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(fmt[0])
        w.setframerate(fmt[1])
        w.setsampwidth(2)
        w.writeframes(pcm)
    return {
        "provider": "Mazed Percept-1",
        "text": "".join(transcript).strip(),
        "wav": base64.b64encode(buf.getvalue()).decode("ascii"),
    }


async def speak(action, config):
    from livekit import api, rtc
    from livekit.plugins import mazed

    prompt = GUIDE[action]
    if not all(config.values()) or not config["LIVEKIT_URL"].startswith("wss://"):
        raise ValueError("Missing voice configuration")
    key, secret = config["LIVEKIT_API_KEY"], config["LIVEKIT_API_SECRET"]
    room = rtc.Room()
    name = "brain-demo-" + uuid4().hex
    token = (
        api.AccessToken(key, secret)
        .with_identity("robot-brain")
        .with_kind("agent")
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room=name,
                can_publish=False,
                can_subscribe=True,
                can_publish_data=True,
            )
        )
        .to_jwt()
    )
    model = mazed.realtime.RealtimeModel(
        voice="sophie",
        room=room,
        api_key=config["MAZED_API_KEY"],
        livekit_url=config["LIVEKIT_URL"],
        livekit_api_key=key,
        livekit_api_secret=secret,
    )
    session = model.session()
    try:
        await asyncio.wait_for(room.connect(config["LIVEKIT_URL"], token), 15)
        await session.update_instructions(INSTRUCTIONS)
        generation = await session.generate_reply(instructions=prompt)
        return await asyncio.wait_for(collect(generation), 25)
    finally:
        try:
            await session.aclose()
            await model.aclose()
        finally:
            await room.disconnect()
