from fastapi.testclient import TestClient

from mazed.api import create_app


def test_local_api(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BRAIN_TOKEN", "test-token")
    with TestClient(create_app()) as client:
        assert client.get("/state").status_code in (401, 403)
        client.headers.update({"Authorization": "Bearer test-token"})
        assert client.post("/observe", json={"distress": 8}).status_code == 422
        choice = client.post("/observe", json={"distress": 0.9}).json()
        assert choice["action"] == "offer_help"
        assert client.get("/state").json()["feedback_pending"]
        feedback = {"decision_id": choice["decision_id"], "reward": 1}
        assert client.post("/feedback", json=feedback).json()["weight_change"] > 0
        assert client.post("/feedback", json=feedback).status_code == 409
        assert not client.get("/state").json()["feedback_pending"]
