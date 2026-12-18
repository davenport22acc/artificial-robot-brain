"""Export an offline browser replay of the released EEG scenes.

Run from the repository root with the public-trained checkpoints and verified
UBM Tiny files already installed. No voice provider or personal session is used.
The output is written under ignored data/web-replay-generated.
"""

import asyncio
import hashlib
import json
import os
import tempfile
from pathlib import Path

from eeg.emotion_data import COMMIT, OUT
from eeg.projection import REVISION
from eeg.stage_signal import SCREENED, load_screened
from experiments.cyton_replay import summarize
from mazed.stage_core import Circuit, EncoderProcess
from mazed.stage_voice import GUIDE

DESTINATION = Path("data/web-replay-generated")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, payload):
    path.write_bytes(
        json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
        + b"\n"
    )


async def export(destination):
    if destination.exists():
        raise FileExistsError(destination)
    recording = load_screened()
    if (
        len(recording.windows) != 11
        or recording.total != 11
        or recording.recorded_date is not None
        or recording.ratings.keys() != recording.windows.keys()
    ):
        raise ValueError("Expected the eleven released, rated EEG scenes")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staging = Path(tmp) / "replay"
        staging.mkdir()
        circuit = Circuit()
        encoder = EncoderProcess()
        results = {}
        try:
            await encoder.start()
            for trial, window in recording.windows.items():
                tokens = await encoder.encode(window)
                result = circuit.vote(tokens)
                results[trial] = result
                write_json(
                    staging / f"trial-{trial}.json",
                    {
                        **result,
                        "window": {
                            **window.display(),
                            "ratings": recording.ratings[trial],
                        },
                        "turn": None,
                        "guidance": GUIDE[result["action"]],
                    },
                )
                print("Exported scene", trial, flush=True)
        finally:
            await encoder.close()

        manifest = {
            "trials": list(recording.windows),
            "recordedDate": None,
            "total": recording.total,
            "saved": [],
            "ready": True,
            "failure": None,
            "missing": ["hosted replay"],
            "phase": "idle",
            "recorded": True,
            "format": 1,
            "description": (
                "Previously computed UBM Tiny encoding and neural simulation results "
                "for the eleven released, screened EEG scenes"
            ),
            "encoder": {"model": "facebook/universal-brain-tiny", "revision": REVISION},
            "training": {"dataset": "huytungst/EEGEmotions-27", "revision": COMMIT},
            "seeds": list(range(101, 113)),
            "input_sha256": {
                "released EEG": sha256(SCREENED / "recording.txt"),
                "released ratings and markers": sha256(SCREENED / "events.jsonl"),
                "encoder configuration": sha256(Path("data/tiny/config.json")),
                "encoder weights": sha256(Path("data/tiny/model.safetensors")),
                "public-trained adapter": sha256(OUT / "adapter.npz"),
                "public-trained circuit": sha256(OUT / "brain.npz"),
            },
            "results": summarize(results, recording.ratings),
            "output_sha256": {
                path.name: sha256(path) for path in sorted(staging.iterdir())
            },
        }
        write_json(staging / "manifest.json", manifest)
        staging.rename(destination)
    print("Web replay export complete.", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    asyncio.run(export(DESTINATION))
