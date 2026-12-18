"""Single-robot adapter. No dependency on an LLM, voice provider or EEG libraries."""

import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .circuits import ACTIONS, INHIBITORY, POPULATIONS
from .runtime import Runtime

WEB = Path(__file__).resolve().parent.parent / "web"
LAYOUT = {
    "populations": {k: [s.start, s.stop] for k, s in POPULATIONS.items()},
    "actions": {k: [s.start, s.stop] for k, s in ACTIONS.items()},
    "inhibitory": INHIBITORY.nonzero()[0].tolist(),
}

Unit = Annotated[float, Field(ge=0, le=1)]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Observation(Input):
    distress: Unit


class Measurement(Input):
    decision_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    after: Unit | None


class Coupling(Input):
    value: Unit


def create_app():
    token = os.environ.get("BRAIN_TOKEN")
    open_demo = os.environ.get("DEMO_NO_AUTH") == "1"
    if not token and not open_demo:
        raise RuntimeError(
            "Set BRAIN_TOKEN first, or DEMO_NO_AUTH=1 for a demo bound to 127.0.0.1."
        )
    replay = None
    if os.environ.get("BRAIN_PUBLIC_REPLAY") == "1":
        from eeg.replay import PublicReplay

        if not os.environ.get("BRAIN_PATH"):
            raise ValueError("Choose a fresh BRAIN_PATH for public replay")
        replay = PublicReplay()
    runtime = Runtime(
        os.environ.get("BRAIN_PATH", "data/public-v4/robot.npz"),
        os.environ.get("BRAIN_CALIBRATION"),
        replay=replay,
    )

    @asynccontextmanager
    async def lifespan(app):
        with runtime:
            yield

    def authorize(auth: Annotated[HTTPAuthorizationCredentials, Depends(HTTPBearer())]):
        if not secrets.compare_digest(auth.credentials.encode(), token.encode()):
            raise HTTPException(401, "Invalid token")

    api = APIRouter(dependencies=[] if open_demo else [Depends(authorize)])

    def submit(name, body):
        try:
            return runtime.call(name, **body.model_dump())
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @api.get("/state")
    def state():
        return runtime.call("state")

    @api.post("/observe")
    def observe(body: Observation):
        return submit("observe", body)

    @api.post("/outcome")
    def outcome(body: Measurement):
        return submit("outcome", body)

    @api.post("/coupling")
    def coupling(body: Coupling):
        return submit("coupling", body)

    @api.get("/layout")
    def layout():
        return LAYOUT

    @api.get("/activity")
    def activity(after_ms: int = 0):
        return runtime.activity(after_ms)

    @api.post("/compare")
    def compare(body: Observation):
        try:
            return runtime.compare(body.distress)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    app = FastAPI(title="Adaptive robot brain", lifespan=lifespan)
    app.include_router(api)

    @app.get("/health")
    def health():
        return {"ok": True}

    if WEB.is_dir():
        app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
    return app
