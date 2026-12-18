"""Mazed Percept-1 standalone agent for a single speaker per LiveKit room."""

import asyncio
import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import load_dotenv
from livekit.agents import AgentServer, JobContext, cli, function_tool, llm
from livekit.plugins import mazed

from brain.controller import Controller

load_dotenv(".env.local")
server = AgentServer()
REQUIRED = ("MAZED_API_KEY", "LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET")
BRAIN_URL = os.getenv("BRAIN_URL", "http://127.0.0.1:8743")

INSTRUCTIONS = """
Introduce yourself as a voice for an experimental simulated robot. Ask if the
speaker wants to try a short exercise. Explain that they can stop at any time.
Ask for their current distress on a scale from zero (none) to ten (highest).
Only after they give an explicit number, call observe once with their rating.
Wait for the result. Use its guidance to phrase a brief natural reply in English.
Keep the decision_id private. Never invent a score or claim to read minds,
diagnose someone, feel emotions, or monitor their EEG.
Ask if that response helped. For explicit ratings of helpful, neutral or unhelpful,
call feedback with the most recent decision_id and 1, 0 or -1 respectively.
Wait for feedback to finish before observing another rating. If they decline
feedback, skip learning. If a tool fails, say so and do not invent a decision.
Respect requests for silence or to stop, regardless of the proposed action.
"""


def post_brain(base_url: str, path: str, payload: dict, token: str | None = None) -> dict:
    headers = {"content-type": "application/json"}
    if token:
        headers["authorization"] = f"Bearer {token}"
    request = Request(
        base_url.rstrip("/") + path,
        data=json.dumps(payload).encode(),
        headers=headers,
        method="POST",
    )
    try:
        with urlopen(request, timeout=30) as response:
            return json.load(response)
    except HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        raise llm.ToolError(detail or f"Brain returned {exc.code}") from exc
    except URLError as exc:
        raise llm.ToolError("The robot brain service is not reachable.") from exc


def make_remote_tools(post):
    @function_tool
    async def observe(rating: float) -> dict:
        """Run the neural circuit with the speaker's explicit distress rating from 0 to 10."""
        if isinstance(rating, bool) or not isinstance(rating, (int, float)) or not 0 <= rating <= 10:
            raise llm.ToolError("Ask for a number between zero and ten.")
        decision = await asyncio.to_thread(post, "/observe", {"distress": float(rating) / 10})
        return {key: decision[key] for key in ("decision_id", "action", "guidance")}

    @function_tool
    async def feedback(decision_id: str, reward: float) -> str:
        """Rate the last decision by its exact ID. Use 1 for helpful, 0 for neutral, -1 for unhelpful."""
        if reward not in (-1, 0, 1):
            raise llm.ToolError("Use only -1, 0, or 1 for explicit feedback.")
        await asyncio.to_thread(
            post, "/feedback", {"decision_id": decision_id, "reward": float(reward)}
        )
        return "Feedback recorded."

    return [observe, feedback]


def make_tools(controller: Controller):
    @function_tool
    async def observe(rating: float) -> dict:
        """Run the neural circuit with the speaker's explicit distress rating from 0 to 10."""
        if not 0 <= rating <= 10:
            raise llm.ToolError("Ask for a number between zero and ten.")
        decision = await asyncio.to_thread(controller.observe, rating / 10)
        return {key: decision[key] for key in ("decision_id", "action", "guidance")}

    @function_tool
    async def feedback(decision_id: str, reward: float) -> str:
        """Rate the last decision by its exact ID. Use 1 for helpful, 0 for neutral, -1 for unhelpful."""
        if reward not in (-1, 0, 1):
            raise llm.ToolError("Use only -1, 0, or 1 for explicit feedback.")
        try:
            await asyncio.to_thread(controller.feedback, decision_id, reward)
        except ValueError as exc:
            raise llm.ToolError(str(exc)) from exc
        return "Feedback recorded."

    return [observe, feedback]


def create_session(controller):
    return mazed.PerceptSession(
        instructions=INSTRUCTIONS, voice="sophie", tools=make_tools(controller)
    )


@server.rtc_session(agent_name="robot-brain")
async def entrypoint(ctx: JobContext):
    await ctx.connect()
    token = None if os.getenv("DEMO_NO_AUTH") == "1" else os.getenv("BRAIN_TOKEN")
    tools = make_remote_tools(
        lambda path, payload: post_brain(BRAIN_URL, path, payload, token)
    )
    session = mazed.PerceptSession(instructions=INSTRUCTIONS, voice="sophie", tools=tools)
    try:
        await session.start(ctx.room)
        await session.wait_closed()
    finally:
        await session.aclose()


if __name__ == "__main__":
    missing = [key for key in REQUIRED if not os.getenv(key)]
    if missing:
        raise SystemExit(
            "Set these in .env.local before starting voice: " + ", ".join(missing)
        )
    cli.run_app(server)
