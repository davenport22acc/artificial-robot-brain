"""Export screened Cyton windows locally. The EEG itself remains sensitive.

Run python -m experiments.export_cyton --out data/export [--ratings] with
EEG_DEMO_SESSION pointing to the local experiment folder. No network access.
"""

import argparse
import io
import json
import os
from pathlib import Path

import numpy as np

from eeg.stage_signal import ROOT, Recording, load_session, upload_recording


def screened_files(recording, *, ratings=False):
    """Keep the original eight channels, replacing all time and marker metadata."""
    if not recording.windows:
        raise ValueError("No screened windows to export.")
    raw = io.BytesIO()
    # The stage parser expects time and marker at zero-based columns 22 and 23.
    columns = [
        "Sample Index",
        *(f"EXG Channel {i}" for i in range(8)),
        *(f"Reserved {i}" for i in range(13)),
        "Timestamp",
        "Marker Channel",
    ]
    raw.write(
        b"%OpenBCI Raw EEG Data\n%Number of channels = 8\n%Sample Rate = 250 Hz\n"
        b"%Board = OpenBCI_GUI$BoardCytonSerial\n"
        + ", ".join(columns).encode("ascii")
        + b"\n"
    )
    events = [{"protocol": "de-personal-02"}]
    tick = 0

    def write_row(trial, index, channels, marker):
        nonlocal tick
        stamp = tick / 250
        if marker:
            events.append(
                {
                    "event": "confirmed",
                    "kind": "scene" if marker == 1 else "ratings",
                    "source_trial": trial,
                    "raw_offset": raw.tell(),
                    "board_index": index,
                    "eeg_unix": stamp,
                    "marker": marker,
                }
            )
        values = [index, *channels, *([0] * 13), stamp, marker]
        raw.write((",".join(map(str, values)) + "\n").encode("ascii"))
        tick += 1

    for trial, window in recording.windows.items():
        for i, row in enumerate(window.data):
            write_row(trial, int(row[0]), row[1:9].tolist(), int(i == 0))
        # The importer requires an exclusive end marker on a separate line.
        # Zero-fill it so no sample outside the screened interval is disclosed.
        write_row(trial, (int(window.data[-1, 0]) + 1) % 256, [0] * 8, 2)
        if ratings and trial in recording.ratings:
            scores = recording.ratings[trial]
            events.append(
                {
                    "event": "response",
                    "trial": trial,
                    **{k: scores[k] for k in ("distress", "concern", "help")},
                }
            )
    payload = "".join(json.dumps(e, allow_nan=False) + "\n" for e in events).encode()
    # Verify the exact bytes with the upload path, without a fallback recording.
    check = upload_recording(raw, payload, Recording())
    if (
        list(check.windows) != list(recording.windows)
        or check.ratings != (recording.ratings if ratings else {})
        or any(
            not np.array_equal(check.windows[n].uv, window.uv)
            for n, window in recording.windows.items()
        )
    ):
        raise ValueError("Export did not reproduce the screened windows.")
    return raw.getvalue(), payload


def export_session(folder, out, *, ratings=False, root=ROOT):
    recording = load_session(folder, root)
    raw, events = screened_files(recording, ratings=ratings)
    out.mkdir(parents=True, exist_ok=True)
    files = {"recording.txt": raw, "events.jsonl": events}
    if any((out / name).exists() for name in files):
        raise FileExistsError("Choose an output directory without existing recordings.")
    for name, contents in files.items():
        with (out / name).open("xb") as target:
            target.write(contents)
    return len(recording.windows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--ratings",
        action="store_true",
        help="Include three self-ratings per rated trial.",
    )
    args = parser.parse_args()
    session = os.getenv("EEG_DEMO_SESSION")
    if not session:
        parser.error("Set EEG_DEMO_SESSION to the local experiment folder.")
    count = export_session(Path(session), args.out, ratings=args.ratings)
    print(f"Verified {count} screened windows. Ratings requested: {args.ratings}.")


if __name__ == "__main__":
    main()
