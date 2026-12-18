"""Private, loopback-only EEG demonstration. Start with python -m mazed.stage."""

import asyncio
import base64
import io
import json
import os
import secrets
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict
from starlette.middleware.trustedhost import TrustedHostMiddleware

from eeg.stage_signal import (
    MAX_EVENT_BYTES,
    MAX_RAW_BYTES,
    Recording,
    SignalError,
    live,
    load_screened,
    load_session,
    upload_recording,
)

from .stage_core import Circuit, EncoderProcess
from .stage_voice import GUIDE, settings, speak

BRAIN_ASSETS = {
    "view.js": "application/javascript",
    "stage-ui.js": "application/javascript",
    "stage-replay.js": "application/javascript",
    "plots.js": "application/javascript",
    "stage-icons.js": "application/javascript",
    "three.module.min.js": "application/javascript",
    "GLTFLoader.js": "application/javascript",
    "BufferGeometryUtils.js": "application/javascript",
    "robot-brain.glb": "model/gltf-binary",
    "eeg-headset.glb": "model/gltf-binary",
    "neuron.png": "image/png",
    "bodoni-regular.woff2": "font/woff2",
    "bodoni-italic.woff2": "font/woff2",
    "pinyon.woff2": "font/woff2",
    "stage.css": "text/css",
}


class Choice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["live", "replay", "upload"]
    trial: int | None = None
    upload: str | None = None


class Voice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    turn: str
    cached: bool = False


async def read_upload(request: Request, recorded: Recording):
    """Receive the optional JSONL prefix and original TXT as one bounded binary stream."""
    if (
        request.headers.get("content-type", "").split(";")[0]
        != "application/octet-stream"
    ):
        raise HTTPException(415, "Choose an OpenBCI TXT file.")
    try:
        event_size = int(request.headers.get("x-events-bytes", "0"))
        declared_size = int(request.headers.get("content-length", "0"))
    except ValueError as exc:
        raise HTTPException(400, "Invalid upload lengths.") from exc
    if (
        not 0 <= event_size <= MAX_EVENT_BYTES
        or declared_size > MAX_RAW_BYTES + event_size
    ):
        raise HTTPException(
            413, "Maximum sizes are 128 MiB for EEG and 1 MiB for events."
        )

    events = bytearray()
    with io.BytesIO() as raw:
        async for chunk in request.stream():
            prefix = min(len(chunk), event_size - len(events))
            events.extend(chunk[:prefix])
            if raw.tell() + len(chunk) - prefix > MAX_RAW_BYTES:
                raise HTTPException(413, "EEG exceeds 128 MiB.")
            raw.write(chunk[prefix:])
        if not raw.tell():
            raise HTTPException(400, "Choose a nonempty Cyton TXT recording.")
        return await asyncio.to_thread(upload_recording, raw, bytes(events), recorded)


def create_app():
    audio = Path("data/stage-audio")
    saved = [
        a
        for a in GUIDE
        if (audio / (a + ".wav")).is_file() and (audio / (a + ".json")).is_file()
    ]
    session = os.getenv("EEG_DEMO_SESSION")
    recorded = load_session(Path(session)) if session else load_screened()
    uploaded = None
    encoder = EncoderProcess()
    lock = asyncio.Lock()
    circuit = None
    failure = None
    pending = None
    used = None
    phase = "idle"

    async def warmup():
        nonlocal circuit, failure
        try:
            circuit = await asyncio.to_thread(Circuit)
            await encoder.start()
        except (OSError, ValueError, RuntimeError, KeyError):
            failure = "Model unavailable. Check the local UBM Tiny files, emotion checkpoints and EEG Python."

    @asynccontextmanager
    async def lifespan(app):
        task = asyncio.create_task(warmup())
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            await encoder.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.middleware("http")
    async def local(req: Request, call_next):
        if (
            req.url.path not in ("/", "/robot-fusion.png")
            and req.url.path not in {f"/brain3d/{name}" for name in BRAIN_ASSETS}
            and req.headers.get("x-stage") != "1"
        ):
            return JSONResponse({"detail": "Use the local stage."}, 403)
        if req.headers.get("origin") not in (None, "http://" + req.headers["host"]):
            return JSONResponse({"detail": "Use the local stage."}, 403)
        r = await call_next(req)
        r.headers.update(
            {
                "Cache-Control": "no-store",
                "X-Frame-Options": "DENY",
                "Referrer-Policy": "strict-origin-when-cross-origin"
                if req.url.path == "/"
                else "no-referrer",
                "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; media-src 'self' data:; frame-src https://www.youtube-nocookie.com; frame-ancestors 'none'",
            }
        )
        return r

    @app.get("/")
    def page():
        return FileResponse(Path(__file__).with_name("stage.html"))

    @app.get("/robot-fusion.png")
    def portrait():
        return FileResponse(
            Path(__file__).with_name("robot-fusion.png"), media_type="image/png"
        )

    @app.get("/brain3d/{asset}")
    def brain_asset(asset: str):
        if asset not in BRAIN_ASSETS:
            raise HTTPException(404, "Unknown brain model asset.")
        return FileResponse(
            Path(__file__).with_name("brain3d") / asset,
            media_type=BRAIN_ASSETS[asset],
        )

    @app.get("/status")
    def status():
        return {
            "trials": list(recorded.windows),
            "recordedDate": recorded.recorded_date,
            "total": recorded.total,
            "saved": saved,
            "ready": encoder.ready,
            "failure": failure,
            "missing": [k for k, v in settings().items() if not v],
            "phase": phase,
        }

    @app.post("/upload")
    async def upload(request: Request):
        nonlocal uploaded, phase
        if lock.locked():
            raise HTTPException(409, "Stage busy.")
        async with lock:
            phase = "upload"
            try:
                recording = await read_upload(request, recorded)
            except SignalError as exc:
                raise HTTPException(422, str(exc)) from exc
            finally:
                phase = "idle"
            # Keep only the screened windows from the latest successful upload.
            token = secrets.token_urlsafe(18)
            uploaded = token, recording
            return {
                "upload": token,
                "trials": list(recording.windows),
                "recordedDate": recording.recorded_date,
                "total": recording.total,
                "marked": recording.marked,
            }

    def snapshot(mode, trial, upload):
        if mode == "live":
            try:
                return live(), None
            except SignalError as e:
                raise HTTPException(409, str(e)) from e
        if mode == "upload":
            current = uploaded
            if not current or current[0] != upload:
                raise HTTPException(409, "Upload this recording again.")
            source = current[1]
        elif mode == "replay":
            source = recorded
        else:
            raise HTTPException(404, "Select a recording.")
        if trial not in source.windows:
            raise HTTPException(404, "Select a screened recording.")
        return source.windows[trial], source.ratings.get(trial)

    @app.get("/window")
    def window(mode: str, trial: int | None = None, upload: str | None = None):
        w, ratings = snapshot(mode, trial, upload)
        return {**w.display(), "ratings": ratings}

    @app.post("/decide")
    async def decide(choice: Choice):
        nonlocal pending, used, failure, phase
        if lock.locked() or not encoder.ready:
            raise HTTPException(409, "Model busy or loading.")
        async with lock:
            phase = "input"
            try:
                w, ratings = await asyncio.to_thread(
                    snapshot, choice.mode, choice.trial, choice.upload
                )
            except HTTPException:
                phase = "error"
                raise
            if problems := w.issues():
                phase = "error"
                raise HTTPException(409, " · ".join(problems))
            if choice.mode == "live" and used is not None and w.data[-1, 9] - used < 8:
                raise HTTPException(409, "Wait for eight new seconds of EEG.")
            pending = None
            phase = "encoding"
            try:
                tokens = await encoder.encode(w)
            except Exception as exc:
                phase = "error"
                failure = "Encoder interrupted. Restart the EEG stage."
                await encoder.close()
                raise HTTPException(503, failure) from exc
            phase = "simulating"
            result = await asyncio.to_thread(circuit.vote, tokens)
            if choice.mode == "live":
                used = float(w.data[-1, 9])
            pending = (secrets.token_urlsafe(18), result["action"])
            phase = "decision"
            return {
                **result,
                "window": {**w.display(), "ratings": ratings},
                "turn": pending[0],
                "guidance": GUIDE[result["action"]],
            }

    @app.post("/voice")
    async def voice(request: Voice):
        nonlocal pending, phase
        if lock.locked():
            raise HTTPException(409, "Stage busy.")
        async with lock:
            config = settings()
            if not request.cached and not all(config.values()):
                raise HTTPException(409, "Mazed or LiveKit credentials missing.")
            if pending is None or request.turn != pending[0]:
                raise HTTPException(409, "Run a new decision first.")
            action = pending[1]
            pending = None
            phase = "voice"
            if request.cached:
                if action not in saved:
                    phase = "error"
                    raise HTTPException(409, "No saved Mazed audio for this action.")
                metadata = json.loads(
                    (audio / (action + ".json")).read_text(encoding="utf-8")
                )
                phase = "complete"
                return {
                    "provider": "Saved Mazed Percept-1",
                    "text": metadata["text"],
                    "wav": base64.b64encode(
                        (audio / (action + ".wav")).read_bytes()
                    ).decode("ascii"),
                }
            try:
                result = await asyncio.wait_for(speak(action, config), 65)
                phase = "complete"
                return result
            except Exception as exc:
                phase = "error"
                raise HTTPException(
                    502,
                    "No Mazed audio received. Verify Percept access and LiveKit project settings.",
                ) from exc

    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_app(), host="127.0.0.1", port=8770, access_log=False)
