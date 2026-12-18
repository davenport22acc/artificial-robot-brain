"""Run the installed Mazed dispatcher against the real ASGI service offline."""

import asyncio
import json

import httpx
import pytest

from brain.service import create_app

pytest.importorskip("livekit.plugins.mazed")
from livekit.agents import llm
from livekit.plugins.mazed._tools import run_tool, tool_schemas

from mazed.v4 import VoiceTurn, create_session


def test_v4_shared_voice(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAIN_TOKEN", "fake")
    monkeypatch.setenv("BRAIN_PATH", str(tmp_path / "voice.npz"))
    monkeypatch.delenv("DEMO_NO_AUTH", raising=False)
    monkeypatch.delenv("BRAIN_CALIBRATION", raising=False)
    app = create_app()

    async def exercise():
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://brain.test"
            ) as http,
        ):
            turn = VoiceTurn(http)
            assert create_session(turn).session_id is None
            tools = turn.tools()
            assert {s["name"] for s in tool_schemas(tools)} == {
                "observe",
                "outcome",
                "skip",
            }

            async def invoke(name, **args):
                return await run_tool(
                    tools, {"name": name, "arguments": json.dumps(args)}
                )

            with pytest.raises(llm.ToolError):
                await turn.check()
            http.headers["Authorization"] = "Bearer fake"
            await turn.check()
            assert (await invoke("observe", rating=11))["error"]
            assert (await invoke("outcome", rating=2))["error"]
            result = await invoke("observe", rating=8)
            assert not result["error"]
            choice = json.loads(result["output"])
            assert set(choice) == {"action", "guidance"}
            view = (await http.get("/activity")).json()
            assert view["state"]["version"] == 4
            assert view["turn"]["pending"]
            assert view["turn"]["action"] == choice["action"]
            assert any(w["kind"] == "decision" for w in view["windows"])
            assert (await invoke("observe", rating=5))["error"]
            assert (await invoke("outcome", rating=-1))["error"]
            assert not (await invoke("outcome", rating=3))["error"]
            assert (await invoke("outcome", rating=3))["error"]
            view = (await http.get("/activity")).json()
            assert not view["turn"]["pending"] and view["turn"]["reward"] > 0
            assert view["state"]["episodes"] == 1
            assert not (await invoke("observe", rating=0))["error"]
            assert not (await invoke("skip"))["error"]
            assert (await http.get("/activity")).json()["turn"]["reward"] is None
            assert not (await invoke("observe", rating=10))["error"]
            await turn.disconnect()
            assert not (await http.get("/state")).json()["decision_id"]
            # The operator can close a turn. A stale voice session must never
            # skip or update a different speaker's pending decision.
            await turn.observe(7)
            await http.post(
                "/outcome", json={"decision_id": turn.pending, "after": None}
            )
            other = VoiceTurn(http)
            await other.observe(4)
            assert (await invoke("outcome", rating=0))["error"]
            assert (await http.get("/state")).json()["decision_id"] == other.pending
            await other.disconnect()

    asyncio.run(exercise())


def test_refuse_legacy_service():
    async def exercise():
        async with httpx.AsyncClient(
            base_url="http://brain.test",
            transport=httpx.MockTransport(
                lambda req: httpx.Response(200, json={"version": 1})
            ),
        ) as http:
            with pytest.raises(llm.ToolError, match="v4"):
                await VoiceTurn(http).check()

    asyncio.run(exercise())
