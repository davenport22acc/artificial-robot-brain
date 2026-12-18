"""Optional single-robot HTTP adapter. The LiveKit agent calls Python directly."""

import os
import secrets
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from brain.controller import Controller


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    distress: float = Field(ge=0, le=1)


class Feedback(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    decision_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    reward: float = Field(ge=-1, le=1)


class Coupling(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: float = Field(ge=0, le=1)


def create_app():
    demo = os.environ.get("DEMO_NO_AUTH") == "1"
    token = os.environ.get("BRAIN_TOKEN")
    if not demo and not token:
        raise RuntimeError("Set BRAIN_TOKEN to a random secret before serving.")

    def authorize(
        auth: Annotated[
            HTTPAuthorizationCredentials | None, Depends(HTTPBearer(auto_error=False))
        ],
    ):
        if demo:
            return
        supplied = auth.credentials.encode() if auth is not None else b""
        if auth is None or not secrets.compare_digest(supplied, token.encode()):
            raise HTTPException(401, "Invalid token")

    def reject_cross_site(request: Request):
        site = request.headers.get("sec-fetch-site")
        if site is not None and site not in {"same-origin", "none"}:
            raise HTTPException(403, "Cross-site request refused")

    app = FastAPI(title="Robot Brain", dependencies=[Depends(authorize)])
    controller = Controller(Path("data/http.npy"))
    writes = [Depends(reject_cross_site)]

    @app.post("/observe", dependencies=writes)
    def observe(body: Observation):
        return controller.observe(body.distress)

    @app.get("/state")
    def state():
        return controller.state()

    @app.get("/trace")
    def trace():
        return controller.trace()

    @app.post("/feedback", dependencies=writes)
    def feedback(body: Feedback):
        try:
            return controller.feedback(body.decision_id, body.reward)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/coupling", dependencies=writes)
    def coupling(body: Coupling):
        try:
            return controller.set_coupling(body.value)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    web = Path("web")
    web.mkdir(exist_ok=True)
    # Mounted last so /observe, /state, /trace, /feedback and /coupling stay API routes.
    # Static files are outside the bearer dependency; the API routes are not.
    app.mount("/", StaticFiles(directory=web, html=True), name="web")
    return app
