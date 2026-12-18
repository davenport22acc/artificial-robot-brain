"""Frozen eight-second transfer from Cyton to the emotion circuit."""

import asyncio
import json
import os
import sys
from collections import Counter
from copy import deepcopy

import numpy as np

from brain.mediator import respond, secrete
from brain.runtime import load
from eeg.emotion import OUT, EmotionAdapter
from eeg.stage_signal import SignalError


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
            self.proc.terminate()
            await self.proc.wait()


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
        _, rates = self.adapter.present(b, tokens)
        spikes = b.last_window[1]
        signal = secrete(b, rates)
        twin = deepcopy(b) if signal["peak"] > 0 else None
        action = respond(b, signal)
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
        }
