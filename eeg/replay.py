"""Opt-in public replay. Never load a live headset stream or a user's checkpoint."""

import numpy as np

from brain.runtime import load

from .adapter import Adapter
from .learn import OUT, dataset


class PublicReplay:
    def __init__(self):
        self.brain = load(OUT / "brain.npz")
        if (
            self.brain.version != 4
            or self.brain.ms
            or self.brain.history
            or self.brain.pending
        ):
            raise ValueError("Expected a fresh v4 public training checkpoint")
        self.adapter = Adapter.load(OUT / "adapter.npz")
        index, z, _ = dataset()
        # Alternate R01/R02 for the same participant and window offset.
        held = (
            np.flatnonzero(index[:, 0] > 9).reshape(3, 2, 7).transpose(0, 2, 1).ravel()
        )
        self.index = index[held]
        self.features = z[held]

    def present(self):
        i = len(self.brain.history)
        if i >= len(self.index):
            raise ValueError("All public windows played. Restart with a new demo path.")
        _, rates = self.adapter.present(self.brain, self.features[i])
        subject, run, second = self.index[i]
        return {
            "subject": int(subject),
            "run": int(run),
            "second": int(second),
            "open_hz": float(rates[0]),
            "closed_hz": float(rates[1]),
            "prediction": "closed" if rates[1] > rates[0] else "open",
        }
