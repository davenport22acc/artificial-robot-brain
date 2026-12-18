"""Recorded EEG and the boundary between simulation and speech."""

import asyncio
import base64
import io
import wave
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from mazed.stage_core import PartialAdapter


def test_transfer_only_uses_two_views_at_four_sites():
    adapter = PartialAdapter(np.zeros((8, 9600)), np.ones((8, 9600)))
    z = np.ones((4, 16, 192))
    z[1, ::2] *= -1
    scores = adapter.scores(z)
    np.testing.assert_array_equal(scores[:4], 0)
    np.testing.assert_array_equal(scores[:, 2], 0)
    np.testing.assert_array_equal(
        scores[4:, :2], [[192, 0], [0, 192], [192, 0], [192, 0]]
    )
    with pytest.raises(ValueError):
        adapter.scores(z[:3])


def test_reply_requires_non_silent_audio():
    pytest.importorskip("dotenv")
    from mazed.stage_voice import collect

    async def stream(*items):
        for item in items:
            yield item

    def reply(pcm):
        frame = SimpleNamespace(num_channels=1, sample_rate=24000, data=pcm)
        msg = SimpleNamespace(
            audio_stream=stream(frame), text_stream=stream("Hello", ".")
        )
        return asyncio.run(collect(SimpleNamespace(message_stream=stream(msg))))

    with pytest.raises(ValueError, match="No audio"):
        reply(bytes(64))
    result = reply(b"\x01\x00" * 32)
    assert result["text"] == "Hello."
    with wave.open(io.BytesIO(base64.b64decode(result["wav"]))) as audio:
        assert (audio.getframerate(), audio.getnframes()) == (24000, 32)


def test_one_recorded_decision_can_only_request_its_own_reply(monkeypatch, tmp_path):
    pytest.importorskip("dotenv")
    from mazed import stage

    sent = []
    clip = SimpleNamespace(issues=list, display=lambda: {"trial": 10})

    class Encoder:
        ready = False

        async def start(self):
            self.ready = True

        async def close(self):
            self.ready = False

        async def encode(self, window):
            assert window is clip
            return "encoded"

    def vote(tokens):
        assert tokens == "encoded"
        return {"action": "listen"}

    async def speak(action, config):
        sent.append(action)
        return {"text": "Hi"}

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EEG_DEMO_SESSION", str(tmp_path))
    monkeypatch.setattr(stage, "replay", lambda _: {10: clip})
    monkeypatch.setattr(stage, "EncoderProcess", Encoder)
    monkeypatch.setattr(stage, "Circuit", lambda: SimpleNamespace(vote=vote))
    monkeypatch.setattr(stage, "settings", lambda: {"test": "test-key"})
    monkeypatch.setattr(stage, "speak", speak)
    with TestClient(stage.create_app(), base_url="http://127.0.0.1") as c:
        image = c.get("/robot-fusion.png")
        assert image.status_code == 200
        assert image.headers["content-type"] == "image/png"
        model = c.get("/brain3d/eeg-headset.glb")
        assert model.status_code == 200 and model.content[:4] == b"glTF"
        assert c.get("/brain3d/build_model.py").status_code == 403
        assert c.get("/status").status_code == 403
        c.headers.update({"X-Stage": "1"})
        assert (
            c.get("/status", headers={"Origin": "http://example.org"}).status_code
            == 403
        )
        for _ in range(50):
            status = c.get("/status")
            if status.json()["ready"]:
                break
        assert status.json()["ready"] and "test-key" not in status.text
        assert c.post("/decide", json={"mode": "replay", "trial": 9}).status_code == 404
        decision = c.post("/decide", json={"mode": "replay", "trial": 10}).json()
        payload = {"turn": decision["turn"]}
        assert (
            c.post("/voice", json={**payload, "action": "recharge"}).status_code == 422
        )
        assert c.get("/status").json()["phase"] == "decision"
        assert c.post("/voice", json=payload).status_code == 200
        assert c.get("/status").json()["phase"] == "complete"
        assert c.post("/voice", json=payload).status_code == 409
        assert sent == ["listen"]
        clip.issues = lambda: ["large swing"]
        assert (
            c.post("/decide", json={"mode": "replay", "trial": 10}).status_code == 409
        )
