"""Mazed Percept-1 standalone agent for a single speaker per LiveKit room."""

import asyncio
import os

from dotenv import load_dotenv
from livekit.agents import AgentServer, JobContext, cli, function_tool, llm
from livekit.plugins import mazed

from mazed.brain_client import BrainClient

load_dotenv(".env.local")
server = AgentServer()
REQUIRED = ("MAZED_API_KEY", "LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET")

INSTRUCTIONS = """
Introduce yourself as a voice for an experimental simulated robot. Ask if the
speaker wants to try a short exercise. Explain that they can stop at any time.
Say that this brain was trained before the conversation. Ask for their current
feeling on a scale from zero (none) to ten (highest). Only after they give an
explicit number, call observe once with their rating. Wait for the result. Use
its guidance to phrase a brief natural reply in English. Keep the decision_id
private. Never invent a score or claim to read minds, diagnose someone, feel
emotions, or monitor their EEG. Ask how they feel now, again from zero to ten.
Call again with the most recent decision_id and that number. Wait for it to
finish before observing another rating. If they decline a second number, call
skip. If a tool fails, say so and do not invent a decision. Respect requests
for silence or to stop, regardless of the proposed action.
"""


def make_tools(client: BrainClient):
    @function_tool
    async def observe(rating: float) -> dict:
        """Send the speaker's explicit feeling from 0 to 10 into the trained brain."""
        if isinstance(rating, bool) or not isinstance(rating, (int, float)) or not 0 <= rating <= 10:
            raise llm.ToolError("Ask for a number between zero and ten.")
        try:
            return await asyncio.to_thread(client.observe, rating)
        except ValueError as exc:
            raise llm.ToolError(str(exc)) from exc

    @function_tool
    async def again(decision_id: str, rating: float) -> str:
        """Record how the speaker feels now, from 0 to 10, for the last decision."""
        if isinstance(rating, bool) or not isinstance(rating, (int, float)) or not 0 <= rating <= 10:
            raise llm.ToolError("Ask for a number between zero and ten.")
        try:
            await asyncio.to_thread(client.outcome, decision_id, rating)
        except ValueError as exc:
            raise llm.ToolError(str(exc)) from exc
        return "Second feeling recorded."

    @function_tool
    async def skip(decision_id: str) -> str:
        """Close the last decision when the speaker gives no second number."""
        try:
            await asyncio.to_thread(client.outcome, decision_id, None)
        except ValueError as exc:
            raise llm.ToolError(str(exc)) from exc
        return "No second feeling. The brain stayed as it was."

    return [observe, again, skip]


def create_session(client):
    return mazed.PerceptSession(
        instructions=INSTRUCTIONS, voice="sophie", tools=make_tools(client)
    )


@server.rtc_session(agent_name="robot-brain")
async def entrypoint(ctx: JobContext):
    await ctx.connect()
    session = create_session(BrainClient())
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
