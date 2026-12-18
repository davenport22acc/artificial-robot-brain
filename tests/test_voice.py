"""Offline contract check with the pinned Mazed plugin's actual dispatcher."""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from brain.service import create_app
from mazed.brain_client import BrainClient

pytest.importorskip("livekit.plugins.mazed")
from livekit.plugins.mazed._tools import run_tool, tool_schemas

from mazed.agent import create_session, make_tools


def test_percept_tools(tmp_path, monkeypatch):
    monkeypatch.delenv("BRAIN_TOKEN", raising=False)
    monkeypatch.setenv("DEMO_NO_AUTH", "1")
    monkeypatch.setenv("BRAIN_PATH", str(tmp_path / "voice.npz"))
    monkeypatch.delenv("BRAIN_CALIBRATION", raising=False)
    with TestClient(create_app()) as http:

        def poster(path, body):
            response = http.post(path, json=body)
            if response.status_code >= 400:
                raise ValueError(response.text)
            return response.json()

        client = BrainClient(poster=poster)
        assert create_session(client).session_id is None
        tools = make_tools(client)
        assert {schema["name"] for schema in tool_schemas(tools)} == {
            "observe",
            "again",
            "skip",
        }

        def invoke(name, **kwargs):
            return asyncio.run(
                run_tool(tools, {"name": name, "arguments": json.dumps(kwargs)})
            )

        assert invoke("observe", rating=12)["error"]
        result = invoke("observe", rating=9)
        assert not result["error"]
        choice = json.loads(result["output"])
        assert choice["action"] in {"listen", "offer_help", "recharge"}
        assert set(choice) == {"action", "decision_id", "guidance"}
        args = {"decision_id": choice["decision_id"], "rating": 4}
        assert not invoke("again", **args)["error"]
        assert invoke("again", **args)["error"]
