"""Session persistence and an optional background neural clock for one robot."""

import json
import os
from pathlib import Path
from threading import Event, Lock, Thread

import numpy as np

from eeg.calibrate import configure

from .homeostasis import AdaptiveBrain


def save(brain, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        k: getattr(brain, k)
        for k in (
            "ms",
            "energy",
            "fatigue",
            "plastic",
            "coupling",
            "history",
            "pending",
            "rates",
            "last_action",
        )
    }
    metadata.update(
        version=brain.version,
        rng=brain.rng.bit_generator.state,
        exc_decay=brain.cells.exc_decay,
        inh_decay=brain.cells.inh_decay,
    )
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(
            stream,
            metadata=json.dumps(metadata, allow_nan=False),
            weights=brain.weights,
            social_edges=brain.social_edges,
            eligibility=brain.eligibility if brain.pending else np.empty(0),
            **{
                name: getattr(brain.cells, name)
                for name in brain.cells.checkpoint_fields
            },
        )
    os.replace(temp, path)


def load(path):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        if meta["version"] not in (2, 3):
            raise ValueError("Incompatible checkpoint")
        brain = AdaptiveBrain(
            version=meta["version"],
            energy=meta["energy"],
            fatigue=meta["fatigue"],
            coupling=meta["coupling"],
            plastic=meta["plastic"],
        )
        for name in ("history", "pending", "ms", "rates", "last_action"):
            setattr(brain, name, meta[name])
        brain.rng.bit_generator.state = meta["rng"]
        for key in ("weights", "social_edges", *brain.cells.checkpoint_fields):
            owner = brain if key in ("weights", "social_edges") else brain.cells
            value = data[key]
            if value.shape != getattr(owner, key).shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid {key} in checkpoint")
            if key == "reserve" and ((value < 0) | (value > 1)).any():
                raise ValueError("Invalid cell reserve")
            if key == "refractory" and (
                value.dtype.kind != "i" or ((value < 0) | (value > 2)).any()
            ):
                raise ValueError("Invalid refractory timer")
            setattr(owner, key, value)
        if brain.pending:
            brain.eligibility = data["eligibility"]
            if (
                brain.eligibility.shape != (40, 20)
                or not np.isfinite(brain.eligibility).all()
            ):
                raise ValueError("Invalid pending eligibility")
        for key in ("exc_decay", "inh_decay"):
            if not 0 < meta[key] < 1:
                raise ValueError("Invalid decay")
            setattr(brain.cells, key, meta[key])
        return brain


class Runtime:
    """One writer per checkpoint. The clock adds idle windows between calls."""

    def __init__(self, path, calibration=None):
        self.path = Path(path)
        self.lock = Lock()
        self.stopping = Event()
        self.thread = Thread(target=self._clock, daemon=True)
        self.brain = load(path) if self.path.exists() else AdaptiveBrain()
        if calibration:
            if self.path.exists():
                raise ValueError(
                    "Resume with the saved calibration or use a new checkpoint"
                )
            configure(self.brain, calibration)

    def _clock(self):
        while not self.stopping.wait(0.05):
            with self.lock:
                self.brain.idle(50)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stopping.set()
        self.thread.join()
        with self.lock:
            save(self.brain, self.path)

    def call(self, operation, **args):
        with self.lock:
            if operation == "state":
                return self.brain.state()
            if operation == "observe":
                result, _ = self.brain.observe(**args)
            elif operation == "outcome":
                result = self.brain.outcome(**args)
            elif operation == "coupling":
                self.brain.set_coupling(**args)
                result = self.brain.state()
            else:
                raise ValueError("Unknown operation")
            save(self.brain, self.path)
            return result
