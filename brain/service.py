"""Single-robot adapter. No dependency on an LLM, voice provider or EEG libraries."""

import os
import secrets
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field

from .runtime import Runtime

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
    if not token:
        raise RuntimeError("Set BRAIN_TOKEN first")
    runtime = Runtime(
        os.environ.get("BRAIN_PATH", "data/public-v3/robot.npz"),
        os.environ.get("BRAIN_CALIBRATION"),
    )

    @asynccontextmanager
    async def lifespan(app):
        with runtime:
            yield

    def authorize(auth: Annotated[HTTPAuthorizationCredentials, Depends(HTTPBearer())]):
        if not secrets.compare_digest(auth.credentials.encode(), token.encode()):
            raise HTTPException(401, "Invalid token")

    app = FastAPI(
        title="Adaptive robot brain",
        lifespan=lifespan,
        dependencies=[Depends(authorize)],
    )

    def submit(name, body):
        try:
            return runtime.call(name, **body.model_dump())
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/state")
    def state():
        return runtime.call("state")

    @app.post("/observe")
    def observe(body: Observation):
        return submit("observe", body)

    @app.post("/outcome")
    def outcome(body: Measurement):
        return submit("outcome", body)

    @app.post("/coupling")
    def coupling(body: Coupling):
        return submit("coupling", body)

    return app
