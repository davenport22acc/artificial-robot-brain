"""Session persistence and an optional background neural clock for one robot."""

import json
import os
from collections import deque
from copy import deepcopy
from pathlib import Path
from threading import Event, Lock, Thread

import numpy as np

from eeg.calibrate import configure

from .biophysics import POOL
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
        if meta["version"] not in (2, 3, 4):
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
            if (
                key in ("reserve", "gates", "oxygen", "glucose")
                and ((value < 0) | (value > 1)).any()
            ):
                raise ValueError(f"Invalid {key} range")
            if key == "atp" and ((value < 0) | (value > POOL)).any():
                raise ValueError("Invalid ATP pool")
            if key == "sodium_load" and (value < 0).any():
                raise ValueError("Negative excess sodium")
            if key == "refractory" and (
                value.dtype.kind != "i" or ((value < 0) | (value > 2)).any()
            ):
                raise ValueError("Invalid refractory timer")
            setattr(owner, key, value)
        if brain.version == 4:
            brain.cells.refresh_state()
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

    def __init__(self, path, calibration=None, *, replay=None):
        self.path = Path(path)
        self.lock = Lock()
        self.stopping = Event()
        self.thread = Thread(target=self._clock, daemon=True)
        self.replay = replay
        if replay is not None:
            if self.path.exists() or calibration:
                raise ValueError(
                    "Public replay needs a fresh output path and no extra calibration"
                )
            self.brain = replay.brain
        else:
            self.brain = load(path) if self.path.exists() else AdaptiveBrain()
        self.windows = deque(maxlen=80)
        self.report = None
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
                self._keep("idle")

    def _keep(self, kind):
        start, spikes = self.brain.last_window
        t, n = np.nonzero(spikes)
        self.windows.append(
            {
                "kind": kind,
                "start_ms": int(start),
                "duration_ms": len(spikes),
                "t": t.tolist(),
                "n": n.tolist(),
                "rates_hz": self.brain.rates,
            }
        )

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
                if self.replay is not None:
                    if not 0 <= args["distress"] <= 1:
                        raise ValueError("Distress must be in [0, 1]")
                    report = self.replay.present()
                    self._keep("public_eeg")
                result, _ = self.brain.observe(**args)
                if self.replay is not None:
                    self.brain.pending["public_eeg"] = report
                    result["public_eeg"] = report
                self._keep("decision")
                self.report = {
                    "kind": "decision",
                    "id": result["decision_id"],
                    "action": result["action"],
                    "distress": args["distress"],
                }
            elif operation == "outcome":
                before = self.brain.ms
                result = self.brain.outcome(**args)
                if self.brain.ms != before:
                    self._keep("outcome")
                self.report = {
                    "kind": "outcome",
                    "id": result["decision_id"],
                    "after": result["after"],
                    "reward": result["reward"],
                    "weight_change": result["weight_change"],
                    "coupling_after": result["coupling_after"],
                    "plastic": self.brain.plastic,
                }
            elif operation == "coupling":
                self.brain.set_coupling(**args)
                result = self.brain.state()
            else:
                raise ValueError("Unknown operation")
            save(self.brain, self.path)
            return result

    def activity(self, after_ms):
        with self.lock:
            # A voice worker may drive the turn while the stage only polls.
            b = self.brain
            last = b.pending or (b.history[-1] if b.history else None)
            turn = None
            if last:
                turn = {
                    "decision_id": last["decision_id"],
                    "action": last["action"],
                    "pending": b.pending is not None,
                    "reward": last.get("reward"),
                    "weight_change": last.get("weight_change"),
                }
                if "public_eeg" in last:
                    turn["public_eeg"] = last["public_eeg"]
            return {
                "turn": turn,
                "simulated_ms": self.brain.ms,
                "state": self.brain.state(),
                "plastic": self.brain.plastic,
                "report": self.report,
                "windows": [w for w in self.windows if w["start_ms"] >= after_ms],
            }

    def compare(self, distress):
        """Same state and noise, with the social-to-affect wire off and fully on."""
        with self.lock:
            if self.brain.pending:
                raise ValueError("Remeasure or skip the pending decision first")
            runs = {}
            for name, coupling in (("uncoupled", 0.0), ("coupled", 1.0)):
                twin = deepcopy(self.brain)
                twin.set_coupling(coupling)
                state, _ = twin.observe(distress)
                start, spikes = twin.last_window
                t, n = np.nonzero(spikes)
                runs[name] = {
                    "action": state["action"],
                    "rates_hz": state["rates_hz"],
                    "window": {
                        "start_ms": int(start),
                        "duration_ms": len(spikes),
                        "t": t.tolist(),
                        "n": n.tolist(),
                    },
                }
            return runs
