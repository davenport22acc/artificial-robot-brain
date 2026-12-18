"""Fit and checkpoint the public eight-site adapter and social synapses."""

from copy import deepcopy
from pathlib import Path

import numpy as np

from brain.homeostasis import AdaptiveBrain
from brain.runtime import save

from .adapter import Adapter, teach, validate, validate_header
from .calibrate import configure
from .features import SECONDS
from .projection import REVISION

OUT = Path("data/public-adapter")
CALIBRATION = Path("data/public-v4/public_circuit.npz")
EPOCHS = 3


def dataset():
    with np.load(OUT / "windows.npz", allow_pickle=False) as d:
        validate_header(d)
        index, z, y = d["index"], d["z"], d["target"]
    expected = np.array(
        [(s, r, t * SECONDS) for s in range(1, 13) for r in (1, 2) for t in range(7)]
    )
    if not np.array_equal(index, expected):
        raise ValueError("Invalid public participant/run/window index")
    validate("public features", z, (168, 8, 192))
    validate("public targets", y, (168, 8, 3))
    if (y < 0).any() or not np.allclose(y.sum(-1), 1):
        raise ValueError("Invalid band fractions")
    return index, z, y


def initialize():
    with np.load(CALIBRATION, allow_pickle=False) as data:
        if (
            str(data["site"]) != "P7"
            or str(data["revision"]) != REVISION
            or int(data["train_n"]) != 126
            or int(data["test_n"]) != 42
        ):
            raise ValueError("Expected the pinned P7 public calibration and split")
    brain = AdaptiveBrain(seed=7)
    configure(brain, CALIBRATION)
    return brain


def fit(brain, z, bands, labels, epochs=EPOCHS):
    adapter = Adapter.fit(z, bands)
    if len(labels) != len(z) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Invalid eye-state labels")
    rng = np.random.default_rng(2026)
    # Match the membrane state across trials. Only the trained synapses persist.
    warm = deepcopy(brain)
    warm.simulate(100)
    for epoch in range(epochs):
        correct = []
        for i in rng.permutation(len(z)):
            sample = deepcopy(warm)
            sample.social_edges[:] = brain.social_edges
            sample.set_coupling(brain.coupling)
            sample.rng = np.random.default_rng(rng.integers(2**32))
            pre, rates = adapter.present(sample, z[i])
            teach(brain, pre, rates, labels[i])
            correct.append(int(rates[1] > rates[0]) == labels[i])
        print(
            f"Epoch {epoch + 1} online training accuracy {np.mean(correct):.3f}",
            flush=True,
        )
    return adapter


def train():
    index, z, y = dataset()
    mask = index[:, 0] <= 9
    brain = initialize()
    if brain.version != 4:
        raise ValueError("Expected v4")
    before = brain.weights.copy()
    adapter = fit(brain, z[mask], y[mask], index[mask, 1] - 1)
    changes = np.count_nonzero(brain.weights != before)
    if changes == 0:
        raise RuntimeError("Training left the circuit unchanged")
    adapter.save(OUT / "adapter.npz")
    save(brain, OUT / "brain.npz")
    print("Saved adapter and brain. Updated synapses:", changes, flush=True)


if __name__ == "__main__":
    train()
