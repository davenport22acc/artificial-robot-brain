from fastapi.testclient import TestClient

from mazed.api import create_app


def test_local_api(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DEMO_NO_AUTH", raising=False)
    monkeypatch.setenv("BRAIN_TOKEN", "test-token")
    with TestClient(create_app()) as client:
        assert client.get("/state").status_code in (401, 403)
        assert client.get("/trace").status_code in (401, 403)
        assert client.get("/").status_code == 404
        client.headers.update({"Authorization": "Bearer test-token"})
        assert client.post("/observe", json={"distress": 8}).status_code == 422
        choice = client.post("/observe", json={"distress": 0.9}).json()
        assert choice["action"] == "offer_help"
        assert client.get("/state").json()["feedback_pending"]
        feedback = {"decision_id": choice["decision_id"], "reward": 1}
        assert client.post("/feedback", json=feedback).json()["weight_change"] > 0
        assert client.post("/feedback", json=feedback).status_code == 409
        assert not client.get("/state").json()["feedback_pending"]


def test_trace_and_coupling(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DEMO_NO_AUTH", raising=False)
    monkeypatch.setenv("BRAIN_TOKEN", "test-token")
    with TestClient(create_app()) as client:
        client.headers.update({"Authorization": "Bearer test-token"})
        assert client.get("/trace").json()["spikes"] == []
        assert client.post("/coupling", json={"value": 1.5}).status_code == 422
        assert client.post("/coupling", json={"value": -0.1}).status_code == 422
        assert client.post("/coupling", json={"value": True}).status_code == 422
        assert client.post("/coupling", json={}).status_code == 422
        blocked = client.post(
            "/coupling",
            json={"value": 0},
            headers={"Sec-Fetch-Site": "cross-site"},
        )
        assert blocked.status_code == 403
        assert client.post(
            "/coupling",
            json={"value": 0},
            headers={"Sec-Fetch-Site": "same-origin"},
        ).json() == {"coupling": 0.0}
        quiet = client.post("/observe", json={"distress": 1}).json()
        assert quiet["action"] == "listen"
        traced = client.get("/trace").json()
        assert traced["duration_ms"] == 400
        assert len(traced["rates_hz"]["social"]) == 20
        assert traced["populations"]["body"] == [0, 40]
        assert len(traced["inhibitory"]) == 60
        assert traced["spikes"]
        assert traced["coupling"] == 0.0
        assert [ms for ms, _ in traced["spikes"] if not 0 <= ms < 400] == []
        assert client.post("/coupling", json={"value": 1}).json()["coupling"] == 1.0
        assert client.get("/state").json()["coupling"] == 1.0


def test_demo_no_auth_serves_api_and_static_files(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BRAIN_TOKEN", raising=False)
    monkeypatch.setenv("DEMO_NO_AUTH", "1")
    web = tmp_path / "web"
    web.mkdir()
    (web / "index.html").write_text("<!doctype html><title>robot brain</title>")
    with TestClient(create_app()) as client:
        assert "robot brain" in client.get("/").text
        assert client.get("/state").status_code == 200
        assert client.post("/coupling", json={"value": 0.25}).json()["coupling"] == 0.25
        blocked = client.post(
            "/observe",
            json={"distress": 0},
            headers={"Sec-Fetch-Site": "cross-site"},
        )
        assert blocked.status_code == 403
