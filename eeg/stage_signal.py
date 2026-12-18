"""Screen Cyton windows from the local GUI, a configured lab run or an in-memory upload."""

import hashlib
import io
import itertools
import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from .features import SITES, spectrum

SAMPLES = 2000
ROOT = Path.home() / "Documents/OpenBCI_GUI/Recordings"
SCREENED = Path(__file__).resolve().parents[1] / "datasets" / "cyton-screened"
MAX_RAW_BYTES = 128 * 1024**2
MAX_EVENT_BYTES = 1024**2
MAX_LINE = 4096


class SignalError(ValueError):
    pass


def header(f):
    lines = [f.readline(MAX_LINE + 1) for _ in range(5)]
    if not (
        all(len(line) <= MAX_LINE for line in lines)
        and lines[1].strip().endswith(b"= 8")
        and lines[2].strip().endswith(b"= 250 Hz")
        and b"Cyton" in lines[3]
        and [s.strip() for s in lines[4].split(b",")[1:9]]
        == [f"EXG Channel {i}".encode() for i in range(8)]
    ):
        raise SignalError("Use the Cyton 8-channel, 250 Hz TXT recording format.")


def parse(lines):
    if not lines or any(len(line) > MAX_LINE for line in lines):
        raise SignalError("Invalid Cyton row length.")
    try:
        data = np.loadtxt(
            lines, delimiter=",", usecols=(*range(9), 22, 23), ndmin=2, comments=None
        )
    except (ValueError, IndexError) as e:
        raise SignalError("Incomplete Cyton rows. Wait for the next window.") from e
    if (
        len(data) != len(lines)
        or not np.isfinite(data).all()
        or np.any(np.abs(data[:, 1:9]) > 1e9)
        or np.any((data[:, 0] < 0) | (data[:, 0] > 255) | (data[:, 0] % 1 != 0))
        or np.any(np.abs(data[:, 9]) > 1e11)
    ):
        raise SignalError("Invalid Cyton samples.")
    return data


@dataclass
class Window:
    data: np.ndarray
    mode: str
    trial: int | None = None

    @property
    def uv(self):
        return self.data[:, 1:9].T

    def issues(self):
        x = self.uv
        if len(self.data) != SAMPLES:
            return ["Waiting for eight seconds of data."]
        if np.any(np.diff(self.data[:, 0]) % 256 != 1):
            return [
                "Sample index gaps. Move the receiver closer and wait for eight clean seconds."
            ]
        if self.mode != "live" and not regular_timing(self.data):
            return ["Irregular recording timing."]
        _, rms, line = spectrum(x, 250)
        problems = []
        for mask, label in [
            (abs(x).max(1) >= 140625, "near rail"),
            (np.ptp(x, axis=1) >= 600, "large swing"),
            (rms <= 1, "flat"),
            (rms >= 40, "high amplitude"),
            (line >= 4, "50 Hz noise"),
        ]:
            channels = [
                name for name, flag in zip(SITES[1:], mask[1:], strict=True) if flag
            ]
            if channels:
                problems.append(", ".join(channels) + " · " + label)
        return problems

    def display(self):
        # Display only. The encoder receives the measured samples before this FFT.
        x = self.uv
        freq = np.fft.rfftfreq(x.shape[1], 1 / 250)
        y = np.fft.rfft(x, axis=1)
        y[:, (freq < 1) | (freq > 40)] = 0
        wave = np.fft.irfft(y, n=x.shape[1], axis=1)[:, ::2]
        return {
            "source": self.mode,
            "trial": self.trial,
            "end": float(self.data[-1, 9]),
            "samples": len(self.data),
            "sites": SITES,
            "traces": wave.round(2).tolist(),
            "rail": (np.abs(x).max(1) >= 140625).tolist(),
            "issues": self.issues(),
        }


def regular_timing(data):
    return 6.8 <= data[-1, 9] - data[0, 9] <= 9.2 and np.all(np.diff(data[:, 9]) >= 0)


def live(root=ROOT, now=None):
    try:
        path = max(
            root.glob("*/OpenBCI-RAW*.txt"),
            key=lambda p: p.stat().st_mtime,
            default=None,
        )
        stamp = time.time() if now is None else now
        if path is None or stamp - path.stat().st_mtime > 2.5:
            raise SignalError(
                "No current recording. Click Start Data Stream in OpenBCI."
            )
        with path.open("rb") as f:
            header(f)
            start = f.tell()
            tail = max(start, f.seek(0, 2) - 1024 * 1024)
            f.seek(tail)
            if tail != start:
                f.readline()
            lines = f.read().splitlines(keepends=True)
        if lines and not lines[-1].endswith(b"\n"):
            lines.pop()
        if len(lines) < SAMPLES:
            raise SignalError("Collecting the first eight seconds of EEG.")
        data = parse(lines[-SAMPLES:])
        if not -0.5 <= stamp - data[-1, 9] <= 2.5:
            raise SignalError("The last sample is stale. Check OpenBCI streaming.")
        if not regular_timing(data):
            raise SignalError("Irregular stream timing. Wait for a fresh window.")
        return Window(data, "live")
    except OSError as e:
        raise SignalError("Waiting for the local OpenBCI recording.") from e


@dataclass
class Recording:
    """Keep self-reports separate from the EEG window used for inference."""

    windows: dict[int, Window] = field(default_factory=dict)
    ratings: dict[int, dict[str, int]] = field(default_factory=dict)
    total: int = 0
    marked: bool = False
    digest: bytes | None = None

    @property
    def recorded_date(self):
        if self.windows:
            first = next(iter(self.windows.values()))
            if first.data[0, 9] < 86400:  # Relative clock in the shared clips.
                return None
            try:
                return datetime.fromtimestamp(first.data[0, 9]).date().isoformat()
            except (OSError, OverflowError, ValueError):
                return None
        return None


def _read_events(payload):
    try:
        rows = [
            json.loads(line)
            for line in payload.decode("utf-8-sig").splitlines()
            if line.strip()
        ]
    except (ValueError, RecursionError) as exc:
        raise SignalError(
            "Invalid events.jsonl. Use the original Empathy Lab file."
        ) from exc
    if (
        not rows
        or not all(isinstance(row, dict) for row in rows)
        or rows[0].get("protocol") != "de-personal-02"
    ):
        raise SignalError("Expected Empathy Lab protocol de-personal-02.")
    return rows


def _marked_windows(raw, events, mode):
    raw_size = raw.seek(0, 2)
    raw.seek(0)
    header(raw)
    last_end = raw.tell()
    markers = {}
    result = Recording(marked=True)
    ratings = {}
    for event in events:
        if event.get("event") == "response":
            n = event.get("trial")
            answers = {k: event.get(k) for k in ("distress", "concern", "help")}
            if type(n) is int and all(
                type(v) is int and 0 <= v <= 10 for v in answers.values()
            ):
                ratings[n] = answers
        if event.get("event") != "confirmed" or event.get("kind") not in (
            "scene",
            "ratings",
        ):
            continue
        n = event.get("source_trial")
        if (
            type(n) is not int
            or not 1 <= n <= 100000
            or type(event.get("raw_offset")) is not int
            or any(
                type(event.get(k)) not in (int, float)
                for k in ("board_index", "eeg_unix", "marker")
            )
        ):
            raise SignalError("Invalid scene marker.")
        key = event["kind"], n
        if key in markers:
            raise SignalError("Duplicate scene marker.")
        markers[key] = event

    for (kind, n), start in markers.items():
        if kind != "scene":
            continue
        result.total += 1
        stop = markers.get(("ratings", n))
        if stop is None:
            continue  # skipped or interrupted scene
        offset = start["raw_offset"]
        length = stop["raw_offset"] - offset
        if not last_end <= offset < stop["raw_offset"] < raw_size or length >= 2500000:
            raise SignalError("Unexpected scene marker offsets.")
        raw.seek(offset - 1)
        if raw.read(1) != b"\n":
            raise SignalError("Scene markers do not match the recording.")
        chunk = raw.read(length)
        end_line = raw.readline(MAX_LINE + 1)
        if len(chunk) != length or not chunk.endswith(b"\n") or not end_line:
            raise SignalError("Scene markers do not match the recording.")
        last_end = raw.tell()
        data = parse(chunk.splitlines() + [end_line])
        for event, row in [(start, data[0]), (stop, data[-1])]:
            if (
                event.get("board_index"),
                event.get("eeg_unix"),
                event.get("marker"),
            ) != tuple(row[[0, 9, 10]].tolist()):
                raise SignalError("Scene markers do not match the recording.")
        j = (len(data) - 1 - SAMPLES) // 2
        if j >= 0:
            window = Window(data[j : j + SAMPLES].copy(), mode, n)
            if not window.issues():
                result.windows[n] = window
                if n in ratings:
                    result.ratings[n] = ratings[n]
    return result


def load_session(folder, root=ROOT):
    # Only the operator's configured session may reference a local file.
    events = _read_events((folder / "events.jsonl").read_bytes())
    path = Path(events[0]["raw"]).resolve()
    if not path.is_relative_to(root.resolve()) or not path.match("OpenBCI-RAW*.txt"):
        raise SignalError("Unexpected recording location.")
    with path.open("rb") as raw:
        recording = _marked_windows(raw, events, "replay")
        raw.seek(0)
        recording.digest = hashlib.file_digest(raw, "sha256").digest()
    return recording


def replay(folder, root=ROOT):
    return load_session(folder, root).windows


def load_screened():
    """Read the released clips without consulting participant paths."""
    events = _read_events((SCREENED / "events.jsonl").read_bytes())
    with (SCREENED / "recording.txt").open("rb") as raw:
        recording = _marked_windows(raw, events, "replay")
        raw.seek(0)
        recording.digest = hashlib.file_digest(raw, "sha256").digest()
    return recording


def upload_recording(raw: io.BytesIO, events: bytes, recorded: Recording):
    """Parse only the provided bytes. Ignore all paths in uploaded JSON."""
    raw.seek(0)
    if events:
        result = _marked_windows(raw, _read_events(events), "upload")
    elif (
        recorded.digest and hashlib.sha256(raw.getbuffer()).digest() == recorded.digest
    ):
        # A byte-identical copy already has verified offsets and matching responses.
        result = Recording(
            windows={
                n: Window(w.data, "upload", n) for n, w in recorded.windows.items()
            },
            ratings=recorded.ratings,
            total=recorded.total,
            marked=True,
        )
    else:
        header(raw)
        result = Recording()
        rows = iter(lambda: raw.readline(MAX_LINE + 1), b"")
        while lines := list(itertools.islice(rows, SAMPLES)):
            if len(lines) < SAMPLES:
                break
            result.total += 1
            window = Window(parse(lines), "upload", result.total)
            if not window.issues():
                result.windows[result.total] = window
    if not result.windows:
        raise SignalError(
            "No complete eight-second windows passed the Cyton signal checks."
        )
    return result
