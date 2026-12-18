"""Offline contract check with the pinned Mazed plugin's actual dispatcher."""

import asyncio
import json

import pytest

from brain.controller import Controller

pytest.importorskip("livekit.plugins.mazed")
from livekit.agents import llm
from livekit.plugins.mazed._tools import run_tool, tool_schemas

from mazed.legacy_agent import create_session, make_tools


def test_percept_tools(tmp_path):
    controller = Controller(tmp_path / "weights.npy")
    assert create_session(controller).session_id is None
    tools = make_tools(controller)
    assert {schema["name"] for schema in tool_schemas(tools)} == {"observe", "feedback"}

    def invoke(name, **kwargs):
        return asyncio.run(
            run_tool(tools, {"name": name, "arguments": json.dumps(kwargs)})
        )

    assert invoke("observe", rating=12)["error"]
    result = invoke("observe", rating=9)
    assert not result["error"]
    choice = json.loads(result["output"])
    assert choice["action"] == "offer_help"
    assert set(choice) == {"action", "decision_id", "guidance"}
    args = {"decision_id": choice["decision_id"], "reward": 1}
    assert not invoke("feedback", **args)["error"]
    assert invoke("feedback", **args)["error"]
    assert controller.path.exists()


def test_voice_tools_drive_the_shared_brain(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEMO_NO_AUTH", "1")
    monkeypatch.delenv("BRAIN_TOKEN", raising=False)
    from fastapi.testclient import TestClient

    from mazed.api import create_app
    from mazed.legacy_agent import make_remote_tools

    with TestClient(create_app()) as client:
        def post(path, payload):
            response = client.post(path, json=payload)
            if response.status_code >= 400:
                raise llm.ToolError(response.text)
            return response.json()

        tools = make_remote_tools(post)

        def invoke(name, **kwargs):
            return asyncio.run(
                run_tool(tools, {"name": name, "arguments": json.dumps(kwargs)})
            )

        result = invoke("observe", rating=8)
        assert not result["error"]
        choice = json.loads(result["output"])
        assert choice["action"] == "offer_help"
        state = client.get("/state").json()
        assert state["decision_id"] == choice["decision_id"]
        assert client.get("/trace").json()["duration_ms"] == 400
        assert not invoke("feedback", decision_id=choice["decision_id"], reward=1)["error"]
        assert client.get("/state").json()["feedback_pending"] is False
