"""Frozen eight-second transfer from Cyton to the emotion circuit."""

import asyncio
import json
import os
import sys
from collections import Counter
from copy import deepcopy

import numpy as np

from brain.homeostasis import AFFECT
from brain.mediator import TAU_MS, respond, secrete
from brain.runtime import load
from eeg.adapter import BANKS, DURATION
from eeg.emotion import OUT, EmotionAdapter
from eeg.stage_signal import SignalError

BIN_MS = 25


def _affect_trace(raster, signal, atp_mM):
    """Bin the same 1 ms spike raster used by the stage animation."""
    bins = raster[:, BANKS].reshape(-1, BIN_MS, *BANKS.shape)
    rates = bins.mean(axis=(1, 3)) * 1000
    # Each trial starts from the same mediator-free checkpoint. Sample the
    # exponential applied by respond() at the start of each subsequent bin.
    elapsed = np.arange(0, len(raster), BIN_MS) - DURATION
    mediator = np.zeros(len(elapsed))
    after = elapsed >= 0
    mediator[after] = signal["peak"] * np.exp(-elapsed[after] / TAU_MS)
    return {
        "calm_hz": rates[:, 0].tolist(),
        "distress_hz": rates[:, 1].tolist(),
        "mediator": mediator.tolist(),
        "margin_hz": signal["margin_hz"],
        "atp_mM": atp_mM,
    }


def _summarize_affect(runs):
    """Keep the rendered trial separate from the ensemble used to choose an action."""
    first = runs[0]["affect"]
    return {
        "bin_ms": BIN_MS,
        "cue_ms": DURATION,
        "duration_ms": len(first["mediator"]) * BIN_MS,
        "first": first,
        "mean": {
            key: np.mean([r["affect"][key] for r in runs], axis=0).tolist()
            for key in first
        },
        "release_runs": sum(r["release"] > 0 for r in runs),
        "runs": [
            {
                "seed": r["seed"],
                "calm_hz": r["rates"][0],
                "distress_hz": r["rates"][1],
                "margin_hz": r["affect"]["margin_hz"],
                "release": r["release"],
                "atp_cost_mM": r["atp"],
                "action": r["action"],
                "blocked": r["blocked"],
            }
            for r in runs
        ],
    }


class PartialAdapter(EmotionAdapter):
    def scores(self, tokens):
        # Only the four identical posterior sites and time-independent views
        # are available. No imputed electrodes or triplication of the trial.
        if (
            tokens.shape != (4, 16, 192)
            or not np.isfinite(tokens).all()
            or not self.balanced
        ):
            raise ValueError("Expected balanced weights and four posterior sites")
        scores = np.zeros((8, 3))
        for j, feature in enumerate((tokens.mean(1), tokens.std(1))):
            cols = slice(192 * j, 192 * (j + 1))
            scores[4:, j] = (
                (feature - self.mean[4:, cols]) * self.weights[4:, cols]
            ).sum(1)
        return scores


class EncoderProcess:
    def __init__(self):
        self.proc = None
        self.ready = False

    async def start(self):
        default = (
            "data/eeg-env/Scripts/python.exe"
            if sys.platform == "win32"
            else "data/eeg-env/bin/python"
        )
        python = os.getenv("EEG_PYTHON", default)
        self.proc = await asyncio.create_subprocess_exec(
            python,
            "-u",
            "-m",
            "eeg.stage_encoder",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            limit=1024 * 1024,
            env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
        )
        if (
            await asyncio.wait_for(self.proc.stdout.readline(), 180)
        ).strip() != b"ready":
            raise RuntimeError("UBM did not start")
        self.ready = True

    async def encode(self, window):
        if not self.ready:
            raise SignalError("The UBM encoder is still loading.")
        self.proc.stdin.write(
            (json.dumps(window.uv[1:].tolist(), allow_nan=False) + "\n").encode()
        )
        await self.proc.stdin.drain()
        line = await asyncio.wait_for(self.proc.stdout.readline(), 30)
        return np.array(json.loads(line), dtype=np.float32)

    async def close(self):
        self.ready = False
        if self.proc and self.proc.returncode is None:
            # On Windows the venv launcher can exit while the interpreter
            # still waits for input. Send EOF to the encoder before waiting.
            self.proc.stdin.close()
            try:
                await asyncio.wait_for(self.proc.wait(), timeout=12)
            except TimeoutError:
                if self.proc.returncode is None:
                    self.proc.kill()
                await asyncio.wait_for(self.proc.wait(), timeout=5)


class Circuit:
    def __init__(self):
        self.adapter = PartialAdapter.load(OUT / "adapter.npz")
        self.brain = load(OUT / "brain.npz")
        if (
            self.brain.pending
            or self.brain.ms
            or self.brain.history
            or not self.adapter.balanced
        ):
            raise ValueError("Use the clean balanced emotion checkpoint")
        self.brain.plastic = False
        self.brain.simulate(100)

    def decide(self, tokens, seed=101):
        # Independent trials and identical noise across clips and receptor arms.
        b = deepcopy(self.brain)
        b.rng = np.random.default_rng(seed)
        # Mean mM per affect cell at cue onset, either side of secretion,
        # and after action selection. The last interval includes metabolism.
        atp_mM = [float(b.cells.atp[AFFECT].mean())]
        _, rates = self.adapter.present(b, tokens)
        spikes = b.last_window[1]
        atp_mM.append(float(b.cells.atp[AFFECT].mean()))
        signal = secrete(b, rates)
        atp_mM.append(float(b.cells.atp[AFFECT].mean()))
        twin = deepcopy(b) if signal["peak"] > 0 else None
        action = respond(b, signal)
        atp_mM.append(float(b.cells.atp[AFFECT].mean()))
        blocked = respond(twin, signal, blocked=True) if twin is not None else action
        raster = np.concatenate([spikes, b.last_window[1]])
        b.outcome(b.pending["decision_id"], None)
        return {
            "action": action,
            "blocked": blocked,
            "release": signal["released"],
            "atp": signal["atp_cost_mM"],
            "rates": rates.tolist(),
            "seed": seed,
            "spikes": np.argwhere(raster).tolist(),
            "affect": _affect_trace(raster, signal, atp_mM),
        }

    def vote(self, tokens):
        runs = [self.decide(tokens, seed) for seed in range(101, 113)]
        votes = Counter(r["action"] for r in runs)
        # Counter resolves a tie by the first matching vote in fixed seed order.
        action, top = votes.most_common(1)[0]
        return {
            "action": action,
            "votes": votes,
            "tie": list(votes.values()).count(top) > 1,
            "rates": np.mean([r["rates"] for r in runs], axis=0).tolist(),
            "release": float(np.mean([r["release"] for r in runs])),
            "atp": float(np.mean([r["atp"] for r in runs])),
            "changes": sum(r["blocked"] != r["action"] for r in runs),
            "spikes": runs[0]["spikes"],
            "affect": _summarize_affect(runs),
        }
