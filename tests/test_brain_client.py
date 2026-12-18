"""The voice client talks to the same brain service the stage page polls."""

from fastapi.testclient import TestClient

from brain.service import create_app
from mazed.brain_client import BrainClient


def test_client_observe_and_second_feeling(tmp_path, monkeypatch):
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
        choice = client.observe(8)
        assert choice["action"] in {"listen", "offer_help", "recharge"}
        assert set(choice) == {"action", "decision_id", "guidance"}
        activity = http.get("/activity").json()
        assert activity["report"]["kind"] == "decision"
        assert activity["report"]["id"] == choice["decision_id"]
        event = client.outcome(choice["decision_id"], 3)
        assert event["after"] == 0.3
        again = http.get("/activity").json()["report"]
        assert again["kind"] == "outcome"
        assert again["id"] == choice["decision_id"]
