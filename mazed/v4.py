"""Optional single-speaker Mazed worker for the live v4 brain service."""

import asyncio
import logging
import os

import httpx
from dotenv import load_dotenv
from livekit.agents import AgentServer, JobContext, cli, function_tool, llm
from livekit.plugins import mazed

from brain.controller import GUIDANCE

load_dotenv(".env.local")
server = AgentServer()
REQUIRED = ("MAZED_API_KEY", "LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET")
INSTRUCTIONS = """
Introduce yourself as Sophie, the voice of an experimental simulated robot.
Ask whether the speaker wants to try a short exercise. They may stop anytime.
Ask how distressed they feel right now, zero to ten. Only after an explicit
numeric answer call observe once. Never infer a number from speech or EEG.
Follow the returned guidance in a brief natural reply. Then ask how distressed
they feel now on the same scale. Only use outcome for a new explicit number
after your reply. Never turn 'helpful' or silence into a score. If they decline
the second rating or want to stop, use skip for the pending turn. Respect
requests for silence. Never claim to feel emotions, read minds or monitor EEG.
If a tool fails, do not invent results or repeat the request automatically.
"""


def client():
    url = httpx.URL(os.getenv("BRAIN_URL", "http://127.0.0.1:8765"))
    token = os.getenv("BRAIN_TOKEN")
    if url.host not in ("127.0.0.1", "localhost", "::1") and (
        url.scheme != "https" or not token
    ):
        raise ValueError("A remote brain requires HTTPS and BRAIN_TOKEN")
    if not token and os.getenv("DEMO_NO_AUTH") != "1":
        raise ValueError("Set BRAIN_TOKEN or enable a loopback demo explicitly")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return httpx.AsyncClient(
        base_url=url,
        headers=headers,
        trust_env=False,
        timeout=15,
        follow_redirects=False,
    )


def normalize(rating):
    if not 0 <= rating <= 10:
        raise llm.ToolError("Ask for a number between zero and ten.")
    return rating / 10


class VoiceTurn:
    """Keep the pending decision ID in this room, outside model-generated arguments."""

    def __init__(self, http):
        self.http = http
        self.pending = None
        self.lock = asyncio.Lock()

    async def request(self, path, payload=None):
        try:
            if payload is None:
                response = await self.http.get(path)
            else:
                response = await self.http.post(path, json=payload)
            if response.status_code == 409:
                if path == "/outcome":
                    self.pending = None
                raise llm.ToolError("The brain has a conflicting or completed turn.")
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise llm.ToolError(
                "Cannot confirm the brain response. Check the stage."
            ) from exc

    async def check(self):
        state = await self.request("/state")
        if state.get("version") != 4:
            raise llm.ToolError("This worker needs the adaptive v4 brain service.")
        if state.get("decision_id"):
            raise llm.ToolError("Finish the pending turn on the stage first.")

    async def observe(self, rating):
        async with self.lock:
            if self.pending:
                raise llm.ToolError("Finish the current turn first.")
            result = await self.request("/observe", {"distress": normalize(rating)})
            self.pending = result["decision_id"]
            action = result["action"]
            return {"action": action, "guidance": GUIDANCE[action]}

    async def finish(self, after):
        async with self.lock:
            if not self.pending:
                raise llm.ToolError("No current voice decision.")
            await self.request(
                "/outcome", {"decision_id": self.pending, "after": after}
            )
            self.pending = None
            return "Skipped learning." if after is None else "Second rating recorded."

    async def disconnect(self):
        if self.pending:
            try:
                await self.finish(None)
            except llm.ToolError:
                logging.getLogger(__name__).warning(
                    "Check for a pending decision on the stage."
                )

    def tools(self):
        @function_tool
        async def observe(rating: float) -> dict:
            """Use the first explicit 0 to 10 distress rating to choose a response."""
            return await self.observe(rating)

        @function_tool
        async def outcome(rating: float) -> str:
            """Record a new explicit 0 to 10 distress rating after the reply."""
            return await self.finish(normalize(rating))

        @function_tool
        async def skip() -> str:
            """Close the current decision without learning when the speaker declines."""
            return await self.finish(None)

        return [observe, outcome, skip]


def create_session(turn):
    return mazed.PerceptSession(
        instructions=INSTRUCTIONS, voice="sophie", tools=turn.tools()
    )


@server.rtc_session(agent_name="robot-brain")
async def entrypoint(ctx: JobContext):
    async with client() as http:
        turn = VoiceTurn(http)
        await turn.check()
        await ctx.connect()
        session = create_session(turn)
        try:
            await session.start(ctx.room)
            await session.wait_closed()
        finally:
            try:
                await session.aclose()
            finally:
                await turn.disconnect()


if __name__ == "__main__":
    missing = [key for key in REQUIRED if not os.getenv(key)]
    if missing:
        raise SystemExit(
            "Set these in .env.local before starting voice: " + ", ".join(missing)
        )
    cli.run_app(server)
