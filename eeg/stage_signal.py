"""One screened Cyton window from the local GUI or an explicitly selected lab run."""

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import SITES, spectrum

SAMPLES = 2000
ROOT = Path.home() / "Documents/OpenBCI_GUI/Recordings"


class SignalError(ValueError):
    pass


def header(f):
    lines = [f.readline() for _ in range(5)]
    if not (
        b"= 8" in lines[1]
        and b"250 Hz" in lines[2]
        and b"Cyton" in lines[3]
        and [s.strip() for s in lines[4].split(b",")[1:9]]
        == [f"EXG Channel {i}".encode() for i in range(8)]
    ):
        raise SignalError("Use the Cyton 8-channel, 250 Hz TXT recording format.")


def parse(lines):
    try:
        data = np.loadtxt(lines, delimiter=",", usecols=(*range(9), 22, 23), ndmin=2)
    except (ValueError, IndexError) as e:
        raise SignalError("Incomplete Cyton rows. Wait for the next window.") from e
    if not np.isfinite(data).all():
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
        if (
            not 6.8 <= data[-1, 9] - data[0, 9] <= 9.2
            or (np.diff(data[:, 9]) < 0).any()
        ):
            raise SignalError("Irregular stream timing. Wait for a fresh window.")
        return Window(data, "live")
    except OSError as e:
        raise SignalError("Waiting for the local OpenBCI recording.") from e


def replay(folder, root=ROOT):
    # Only use confirmed marker offsets. Ignore all ratings, names and stimuli.
    with (folder / "events.jsonl").open(encoding="utf-8") as f:
        first = json.loads(next(f))
        raw = Path(first["raw"]).resolve()
        if (
            not raw.is_relative_to(root.resolve())
            or not raw.match("OpenBCI-RAW*.txt")
            or first["protocol"] != "de-personal-02"
        ):
            raise SignalError("Unexpected session format or recording location.")
        markers = {
            (e["kind"], e["source_trial"]): e
            for line in f
            if '"confirmed"' in line and (e := json.loads(line))["event"] == "confirmed"
        }
    result = {}
    with raw.open("rb") as f:
        header(f)
        for (kind, n), a in markers.items():
            b = markers.get(("ratings", n))
            if kind != "scene" or not b:
                continue
            f.seek(a["raw_offset"])
            length = b["raw_offset"] - a["raw_offset"]
            if not 0 < length < 2500000:
                raise SignalError("Unexpected scene length.")
            data = parse(f.read(length).splitlines() + [f.readline()])
            for e, row in [(a, data[0]), (b, data[-1])]:
                if (e["board_index"], e["eeg_unix"], e["marker"]) != tuple(
                    row[[0, 9, 10]]
                ):
                    raise SignalError("Scene markers do not match the recording.")
            j = (len(data) - 1 - SAMPLES) // 2
            if j < 0:
                continue
            window = Window(data[j : j + SAMPLES].copy(), "replay", n)
            if not window.issues():
                result[n] = window
    return result
