from copy import deepcopy

import numpy as np
import pytest
from fastapi.testclient import TestClient

from brain.circuits import ACTIONS, MEMORY, OUTPUT, POPULATIONS
from brain.homeostasis import AdaptiveBrain
from brain.runtime import load, save
from brain.service import create_app


def test_symmetric_and_switchable():
    b = AdaptiveBrain()
    reference = ACTIONS["listen"]
    for target in ACTIONS.values():
        np.testing.assert_array_equal(
            b.weights[: OUTPUT.start, reference], b.weights[: OUTPUT.start, target]
        )
        np.testing.assert_array_equal(
            b.weights[reference, reference], b.weights[target, target]
        )
    baseline = b.weights.copy()
    b.set_coupling(0)
    assert not b.weights[POPULATIONS["social"], POPULATIONS["affect"]].any()
    b.set_coupling(0.65)
    np.testing.assert_array_equal(baseline, b.weights)


def test_reward_is_endogenous_and_missing_data_skips_learning():
    b = AdaptiveBrain()
    decision, _ = b.observe(0.9)
    key = decision["decision_id"]
    no_change = deepcopy(b)
    missing = deepcopy(b)
    with pytest.raises(ValueError):
        b.observe(0.2)
    with pytest.raises(ValueError):
        b.set_coupling(0)
    with pytest.raises(ValueError):
        b.outcome("other", 0)
    result = b.outcome(key, 0.2)
    assert result["reward"] - no_change.outcome(key, 0.9)["reward"] == pytest.approx(
        0.65 * (0.9**2 - 0.2**2)
    )
    assert result["weight_change"] > 0
    assert b.coupling != 0.65
    with pytest.raises(ValueError):
        b.outcome(key, 0)
    before = missing.weights.copy()
    assert missing.outcome(key, None)["reward"] is None
    np.testing.assert_array_equal(missing.weights, before)


def test_frozen_and_zero_coupling_controls():
    frozen = AdaptiveBrain(plastic=False)
    initial = frozen.weights.copy()
    decision, _ = frozen.observe(0.9)
    frozen.outcome(decision["decision_id"], 0.1)
    np.testing.assert_array_equal(initial, frozen.weights)
    b = AdaptiveBrain(coupling=0)
    d, _ = b.observe(0.9)
    key = d["decision_id"]
    assert deepcopy(b).outcome(key, 0.1)["reward"] == b.outcome(key, 0.9)["reward"]
    assert b.coupling == 0


def test_persistent_episode_and_clock(tmp_path):
    b = AdaptiveBrain()
    key = b.observe(0.9)[0]["decision_id"]
    b.idle(100)
    path = tmp_path / "robot.npz"
    save(b, path)
    restored = load(path)
    assert restored.state() == b.state()
    assert restored.outcome(key, 0.1) == b.outcome(key, 0.1)
    assert restored.history[-1]["delay_ms"] == 100
    assert np.any(
        restored.weights[MEMORY, OUTPUT] != AdaptiveBrain().weights[MEMORY, OUTPUT]
    )
    save(restored, path)
    resumed = load(path)
    assert resumed.history == b.history
    assert resumed.observe(0.2)[0]["rates_hz"] == b.observe(0.2)[0]["rates_hz"]


def test_service_contract(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAIN_TOKEN", "demo")
    monkeypatch.setenv("BRAIN_PATH", str(tmp_path / "live.npz"))
    monkeypatch.delenv("BRAIN_CALIBRATION", raising=False)
    with TestClient(create_app()) as client:
        assert client.get("/health").json() == {"ok": True}
        assert client.get("/state").status_code in (401, 403)
        client.headers.update({"Authorization": "Bearer demo"})
        assert client.post("/coupling", json={"value": 2}).status_code == 422
        key = client.post("/observe", json={"distress": 0.8}).json()["decision_id"]
        assert client.post("/observe", json={"distress": 0.8}).status_code == 409
        assert (
            client.post("/outcome", json={"decision_id": key, "reward": 1}).status_code
            == 422
        )
        event = {"decision_id": key, "after": 0.3}
        assert client.post("/outcome", json=event).json()["reward"] > 0
        assert client.post("/outcome", json=event).status_code == 409
        assert client.get("/state").json()["episodes"] == 1


def test_dashboard_reads_the_live_windows(tmp_path, monkeypatch):
    monkeypatch.delenv("BRAIN_TOKEN", raising=False)
    monkeypatch.setenv("DEMO_NO_AUTH", "1")
    monkeypatch.setenv("BRAIN_PATH", str(tmp_path / "live.npz"))
    monkeypatch.delenv("BRAIN_CALIBRATION", raising=False)
    with TestClient(create_app()) as client:
        assert client.get("/layout").json()["actions"]["listen"] == [240, 260]
        choice = client.post("/observe", json={"distress": 0.8}).json()
        activity = client.get("/activity").json()
        windows = activity["windows"]
        assert activity["report"]["id"] == choice["decision_id"]
        assert activity["report"]["action"] == choice["action"]
        assert any(w["kind"] == "decision" and w["duration_ms"] == 400 for w in windows)
        assert client.post("/outcome", json={"decision_id": choice["decision_id"], "after": 0.2}).status_code == 200
        assert client.get("/activity").json()["report"]["kind"] == "outcome"
        runs = client.post("/compare", json={"distress": 0.8}).json()
        assert runs["uncoupled"]["window"]["duration_ms"] == 400
        assert runs["coupled"]["window"]["n"]


def test_opponent_context_isolates_credit_and_keeps_action_weights():
    for cue, inactive in [(0, slice(0, 20)), (1, slice(20, 40))]:
        b = AdaptiveBrain()
        initial = b.weights.copy()
        d, _ = b.observe(cue)
        np.testing.assert_array_equal(initial, b.weights)
        assert not b.eligibility[inactive].any()
        b.outcome(d["decision_id"], 1 - cue)
        np.testing.assert_array_equal(
            initial[MEMORY[inactive], OUTPUT], b.weights[MEMORY[inactive], OUTPUT]
        )
