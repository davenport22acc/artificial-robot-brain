"""Use synthetic recordings only, including a rejected scene and private metadata."""

import io
import json

import numpy as np
import pytest

from eeg.stage_signal import Recording, load_session, parse, upload_recording
from experiments.export_cyton import export_session


@pytest.fixture
def session(tmp_path):
    source = tmp_path / "OpenBCI-RAW-private.txt"
    raw = io.BytesIO()
    raw.write(
        b"%private\n%channels = 8\n%rate = 250 Hz\n%Cyton\nIndex,"
        + b",".join(f"EXG Channel {i}".encode() for i in range(8))
        + b"\n"
    )
    events = [{"protocol": "de-personal-02", "raw": str(source)}]
    tick = 0
    for trial in (3, 5, 9):
        for i in range(2005):
            stamp = 1700000000 + tick / 250
            marker = 31 if i == 0 else 41 if i == 2004 else 0
            if marker:
                events.append(
                    {
                        "event": "confirmed",
                        "kind": "scene" if i == 0 else "ratings",
                        "source_trial": trial,
                        "board_index": tick % 256,
                        "eeg_unix": stamp,
                        "raw_offset": raw.tell(),
                        "marker": marker,
                        "prompt": "private",
                    }
                )
            signal = 0 if trial == 5 else 10 * np.sin(2 * np.pi * i / 25)
            channels = [signal + j + trial for j in range(8)]
            values = [
                tick % 256,
                *channels,
                *([1234567] * 13),
                stamp,
                marker,
                "private",
            ]
            raw.write((",".join(map(str, values)) + "\n").encode())
            tick += 1
        events.append(
            {
                "event": "response",
                "trial": trial,
                "distress": trial,
                "concern": 6,
                "help": 0,
                "note": "private",
            }
        )
    source.write_bytes(raw.getvalue())
    (tmp_path / "events.jsonl").write_text(
        "\n".join(map(json.dumps, events)), encoding="utf-8"
    )
    return tmp_path


@pytest.mark.parametrize("ratings", [False, True])
def test_export_screens_and_minimizes_before_reimport(session, ratings):
    output = session / "export"
    original = load_session(session, root=session)
    assert original.total == 3
    assert export_session(session, output, root=session, ratings=ratings) == 2
    raw = (output / "recording.txt").read_bytes()
    payload = (output / "events.jsonl").read_bytes()
    assert b"private" not in raw + payload
    events = list(map(json.loads, payload.splitlines()))
    assert events[0] == {"protocol": "de-personal-02"}
    assert len(events) == (7 if ratings else 5)
    lines = raw.splitlines()[5:]
    assert len(lines) == 4002
    assert all(len(line.split(b",")) == 24 for line in lines)
    assert all(line.split(b",")[9:22] == [b"0"] * 13 for line in lines)
    data = parse(lines)
    np.testing.assert_array_equal(data[:, 9], np.arange(4002) / 250)
    np.testing.assert_array_equal(data[2000::2001, 1:9], 0)
    check = upload_recording(io.BytesIO(raw), payload, Recording())
    assert check.total == 2 and list(check.windows) == [3, 9]
    assert check.ratings == (original.ratings if ratings else {})
    for n, window in check.windows.items():
        np.testing.assert_array_equal(window.uv, original.windows[n].uv)


def test_default_omits_ratings_and_refuses_to_overwrite_session(session):
    output = session / "export"
    export_session(session, output, root=session)
    assert b"response" not in (output / "events.jsonl").read_bytes()
    with pytest.raises(FileExistsError):
        export_session(session, session, root=session)
    assert not (session / "recording.txt").exists()
