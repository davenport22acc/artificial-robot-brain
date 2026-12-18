"""Recorded EEG and the boundary between simulation and speech."""

import asyncio
import base64
import io
import json
import wave
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from eeg.stage_signal import Recording, SignalError, load_session, upload_recording
from mazed.stage_core import PartialAdapter


@pytest.fixture
def cyton_run():
    header = (
        "%OpenBCI Raw EEG Data\n%Number of channels = 8\n%Sample Rate = 250 Hz\n"
        "%Board = OpenBCI_GUI$BoardCytonSerial\nSample Index, "
        + ", ".join(f"EXG Channel {i}" for i in range(8))
        + "\n"
    )
    raw = io.BytesIO()
    raw.write(header.encode())
    events = [{"protocol": "de-personal-02", "raw": "never-open-this.txt"}]
    for i in range(2001):
        stamp = 1700000000 + i / 250
        marker = 2 if i == 0 else 7 if i == 2000 else 0
        if marker:
            events.append(
                {
                    "event": "confirmed",
                    "kind": "scene" if i == 0 else "ratings",
                    "source_trial": 10,
                    "raw_offset": raw.tell(),
                    "board_index": i % 256,
                    "eeg_unix": stamp,
                    "marker": marker,
                }
            )
        amplitude = round(10 * np.sin(2 * np.pi * 10 * i / 250), 3)
        row = [i % 256] + [amplitude] * 8 + [0] * 13 + [stamp, marker]
        raw.write((",".join(map(str, row)) + "\n").encode())
    events.append(
        {"event": "response", "trial": 10, "distress": 2, "concern": 4, "help": 9}
    )
    return raw.getvalue(), b"\n".join(json.dumps(e).encode() for e in events)


def test_auto_match_requires_identical_recording(cyton_run, tmp_path):
    raw, events = cyton_run
    path = tmp_path / "OpenBCI-RAW-test.txt"
    path.write_bytes(raw)
    (tmp_path / "events.jsonl").write_bytes(
        events.replace(b"never-open-this.txt", path.as_posix().encode())
    )
    recorded = load_session(tmp_path, root=tmp_path)
    assert recorded.total == 1 and recorded.marked
    result = upload_recording(io.BytesIO(raw), b"", recorded)
    assert list(result.windows) == [10] and result.marked
    assert result.windows[10].mode == "upload"
    assert result.ratings[10]["distress"] == 2
    result = upload_recording(io.BytesIO(raw + b"\n"), b"", recorded)
    assert list(result.windows) == [1] and not result.marked
    assert not result.ratings and result.total == 1


def test_upload_requires_screened_samples_and_confirmed_offsets(cyton_run):
    raw, events = cyton_run
    result = upload_recording(io.BytesIO(raw), events, Recording())
    assert result.marked and list(result.windows) == [10]
    with pytest.raises(SignalError, match="markers"):
        upload_recording(
            io.BytesIO(raw), events.replace(b'"marker": 7', b'"marker": 9'), Recording()
        )
    with pytest.raises(SignalError, match="No complete"):
        upload_recording(
            io.BytesIO(raw.replace(b"\n100,", b"\n101,")), b"", Recording()
        )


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


@pytest.fixture
def fake_stage(monkeypatch, tmp_path):
    pytest.importorskip("dotenv")
    from mazed import stage

    sent = []
    clip = SimpleNamespace(
        issues=list, display=lambda: {"trial": 10}, data=np.zeros((2000, 11))
    )
    recorded = Recording(windows={10: clip}, total=1, marked=True)

    class Encoder:
        ready = False

        async def start(self):
            self.ready = True

        async def close(self):
            self.ready = False

        async def encode(self, window):
            assert window is clip or window.mode == "upload"
            assert not hasattr(window, "ratings")
            return "encoded"

    def vote(tokens):
        assert tokens == "encoded"
        return {"action": "listen"}

    async def speak(action, config):
        sent.append(action)
        return {"text": "Hi"}

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EEG_DEMO_SESSION", str(tmp_path))
    monkeypatch.setattr(stage, "load_session", lambda _: recorded)
    monkeypatch.setattr(stage, "EncoderProcess", Encoder)
    monkeypatch.setattr(stage, "Circuit", lambda: SimpleNamespace(vote=vote))
    monkeypatch.setattr(stage, "settings", lambda: {"test": "test-key"})
    monkeypatch.setattr(stage, "speak", speak)
    with TestClient(stage.create_app(), base_url="http://127.0.0.1") as c:
        for _ in range(50):
            status = c.get("/status", headers={"X-Stage": "1"})
            if status.json()["ready"]:
                break
        assert status.json()["ready"] and "test-key" not in status.text
        assert status.json()["total"] == 1
        yield c, clip, sent


def test_local_stage_assets_and_access(fake_stage):
    c, _, _ = fake_stage
    page = c.get("/")
    assert (
        "frame-src https://www.youtube-nocookie.com;"
        in page.headers["Content-Security-Policy"]
    )
    assert page.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
    image = c.get("/robot-fusion.png")
    assert image.status_code == 200
    assert image.headers["content-type"] == "image/png"
    model = c.get("/brain3d/eeg-headset.glb")
    assert model.status_code == 200 and model.content[:4] == b"glTF"
    assert c.get("/brain3d/build_model.py").status_code == 403
    assert c.get("/status").status_code == 403
    assert c.post("/upload", content=b"").status_code == 403
    c.headers.update({"X-Stage": "1"})
    assert c.get("/status", headers={"Origin": "http://example.org"}).status_code == 403


def test_upload_contract(fake_stage, cyton_run, tmp_path):
    c, _, _ = fake_stage
    c.headers.update({"X-Stage": "1"})
    raw, events = cyton_run
    headers = {"Content-Type": "application/octet-stream"}
    assert (
        c.post(
            "/upload", headers={**headers, "X-Events-Bytes": "1048577"}, content=raw
        ).status_code
        == 413
    )
    assert (
        c.post(
            "/upload",
            headers={**headers, "Content-Length": "134217729"},
            content=raw,
        ).status_code
        == 413
    )
    first = c.post("/upload", headers=headers, content=raw).json()
    assert not first["marked"] and first["trials"] == [1]
    response = c.post(
        "/upload",
        headers={**headers, "X-Events-Bytes": str(len(events))},
        content=events + raw,
    )
    assert response.status_code == 200 and "never-open" not in response.text
    info = response.json()
    assert info["marked"] and info["trials"] == [10]
    assert c.post("/upload", headers=headers, content=b"malformed").status_code == 422
    selection = {"mode": "upload", "trial": 10, "upload": info["upload"]}
    assert (
        c.get("/window", params={**selection, "upload": first["upload"]}).status_code
        == 409
    )
    preview = c.get("/window", params=selection).json()
    assert preview["ratings"] == {"distress": 2, "concern": 4, "help": 9}
    assert c.post("/decide", json=selection).json()["window"] == preview
    assert not list(tmp_path.iterdir())


def test_one_recorded_decision_can_only_request_its_own_reply(fake_stage):
    c, clip, sent = fake_stage
    c.headers.update({"X-Stage": "1"})
    assert c.post("/decide", json={"mode": "replay", "trial": 9}).status_code == 404
    decision = c.post("/decide", json={"mode": "replay", "trial": 10}).json()
    payload = {"turn": decision["turn"]}
    assert c.post("/voice", json={**payload, "action": "recharge"}).status_code == 422
    assert c.get("/status").json()["phase"] == "decision"
    assert c.post("/voice", json=payload).status_code == 200
    assert c.get("/status").json()["phase"] == "complete"
    assert c.post("/voice", json=payload).status_code == 409
    assert sent == ["listen"]
    clip.issues = lambda: ["large swing"]
    assert c.post("/decide", json={"mode": "replay", "trial": 10}).status_code == 409
