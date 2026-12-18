"""Offline contract check with the pinned Mazed plugin's actual dispatcher."""

import asyncio
import json

import pytest

from brain.controller import Controller

pytest.importorskip("livekit.plugins.mazed")
from livekit.plugins.mazed._tools import run_tool, tool_schemas

from mazed.agent import create_session, make_tools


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
