"""Optional single-robot HTTP adapter. The LiveKit agent calls Python directly."""

import os
import secrets
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field

from brain.controller import Controller


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    distress: float = Field(ge=0, le=1)


class Feedback(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    decision_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    reward: float = Field(ge=-1, le=1)


def create_app():
    token = os.environ.get("BRAIN_TOKEN")
    if not token:
        raise RuntimeError("Set BRAIN_TOKEN to a random secret before serving.")

    def authorize(auth: Annotated[HTTPAuthorizationCredentials, Depends(HTTPBearer())]):
        if not secrets.compare_digest(auth.credentials.encode(), token.encode()):
            raise HTTPException(401, "Invalid token")

    app = FastAPI(title="Robot Brain", dependencies=[Depends(authorize)])
    controller = Controller(Path("data/http.npy"))

    @app.post("/observe")
    def observe(body: Observation):
        return controller.observe(body.distress)

    @app.get("/state")
    def state():
        return controller.state()

    @app.post("/feedback")
    def feedback(body: Feedback):
        try:
            return controller.feedback(body.decision_id, body.reward)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    return app
