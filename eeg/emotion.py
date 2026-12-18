"""Participant-disjoint learning from empathic-pain and calm EEG trials."""

import argparse
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from brain.runtime import save

from .adapter import (
    BANKS,
    DURATION,
    EDGES,
    INPUTS,
    pulse_currents,
    teach_banks,
    validate,
)
from .emotion_data import COMMIT, CONDITIONS, OUT, SITES
from .learn import initialize
from .projection import REVISION

TRAIN = 30
SHAPE = (8, 48, 192)
EPOCHS = 3


def check_header(d):
    if (
        str(d["source"]) != COMMIT
        or str(d["revision"]) != REVISION
        or not np.array_equal(d["conditions"], CONDITIONS)
        or not np.array_equal(d["sites"], SITES)
    ):
        raise ValueError("Unexpected emotion dataset, montage or encoder")


def split():
    with np.load(OUT / "features.npz", allow_pickle=False) as data:
        check_header(data)
        people, z, amplitude = data["people"], data["z"], data["amplitude"]
    validate("public EEG tokens", z, (46, 4, *SHAPE))
    validate("amplitudes", amplitude, (46, 4, 8))
    if people.shape != (46,) or not np.all(np.diff(people) > 0):
        raise ValueError("Expected distinct sorted participants")
    order = np.random.default_rng(2026).permutation(len(people))
    return [(z[ids], amplitude[ids]) for ids in (order[:TRAIN], order[TRAIN:])]


def views(tokens):
    mean = tokens.mean(-2, keepdims=True)
    return (
        mean[..., 0, :],
        tokens.std(-2),
        (tokens - mean).reshape(*tokens.shape[:-2], -1),
    )


def paired_ridge(x):
    """Learn a direction from paired contrasts with a train-only midpoint."""
    n = len(x)
    mean = x.mean(axis=(0, 1))
    scale = np.maximum(x.std(axis=(0, 1)), 1e-6)
    d = (x[:, 1] - x[:, 0]) / (2 * scale)
    gram = d @ d.T
    penalty = np.trace(gram) / n + 1e-8
    alpha = np.linalg.solve(gram + penalty * np.eye(n), np.ones(n))
    w = (d.T @ alpha) / scale
    # Keep one unit of contrast comparable across views.
    gain = np.mean((x[:, 1] - x[:, 0]) @ w) / 2
    return mean, w / max(gain, 1e-6)


@dataclass
class EmotionAdapter:
    mean: np.ndarray
    weights: np.ndarray
    balanced: bool = True

    def __post_init__(self):
        for v in (self.mean, self.weights):
            validate("emotion projection", v, (8, 50 * 192))

    @classmethod
    def fit(cls, pairs):
        validate("paired UBM training data", pairs, (len(pairs), 2, *SHAPE))
        if not len(pairs):
            raise ValueError("Missing EEG pairs")
        components = []
        for x in views(pairs.astype(float)):
            components.append([paired_ridge(x[:, :, i]) for i in range(8)])
        return cls(
            *(
                np.stack(
                    [
                        np.concatenate([view[i][k] for view in components])
                        for i in range(8)
                    ]
                )
                for k in (0, 1)
            )
        )

    def scores(self, tokens):
        validate("single EEG trial", tokens, SHAPE)
        parts = np.split(
            (np.concatenate(views(tokens), axis=-1) - self.mean) * self.weights,
            [192, 384],
            axis=-1,
        )
        return np.stack([part.sum(-1) for part in parts], axis=-1)

    def frequencies(self, tokens):
        # Push-pull code. Four bilateral pairs x three views. Preserve total
        # input drive while encoding deviations on both sides of zero.
        scores = self.scores(tokens)
        if not self.balanced:
            return 40 + 32 * np.tanh(scores.ravel())
        local = scores.reshape(4, 2, 3).mean(axis=1)
        deviation = 32 * np.tanh((local + scores.mean()) / 2)
        return np.stack((40 + deviation, 40 - deviation), axis=1).ravel()

    def present(self, brain, tokens):
        if brain.version != 4 or brain.pending:
            raise ValueError("An idle v4 brain is required")
        hz = self.frequencies(tokens)
        spikes, _ = brain.simulate(DURATION, stimulus=pulse_currents(hz))
        return spikes[:, INPUTS].mean(0) * 1000, spikes[:, BANKS].mean(
            axis=(0, 2)
        ) * 1000

    def save(self, path):
        np.savez_compressed(
            path,
            source=COMMIT,
            conditions=CONDITIONS,
            sites=SITES,
            revision=REVISION,
            mean=self.mean,
            weights=self.weights,
            balanced=self.balanced,
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as d:
            check_header(d)
            return cls(d["mean"], d["weights"], bool(d["balanced"]))


def train(initial=False):
    (z, _), _ = split()
    pairs = z[:, :2]
    adapter = EmotionAdapter.fit(pairs)
    adapter.balanced = not initial
    brain = initialize()
    before = brain.weights.copy()
    budget = brain.social_edges[EDGES].sum(axis=0)
    warm = deepcopy(brain)
    warm.simulate(100)
    rng = np.random.default_rng(42)
    for epoch in range(EPOCHS):
        for idx in rng.permutation(2 * len(pairs)):
            person, target = divmod(idx, 2)
            trial = deepcopy(warm)
            trial.social_edges[:] = brain.social_edges
            trial.set_coupling(brain.coupling)
            trial.rng = np.random.default_rng(rng.integers(2**32))
            pre, rates = adapter.present(trial, pairs[person, target])
            teach_banks(brain, pre, rates, target)
            if initial:
                continue
            # Homeostatic scaling conserves each cell's total input strength.
            edges = brain.social_edges[EDGES]
            brain.social_edges[EDGES] = edges * (
                budget / np.maximum(edges.sum(0), 1e-12)
            )
            brain.set_coupling(brain.coupling)
        print("Completed synaptic training pass", epoch + 1, flush=True)
    changed = np.count_nonzero(before != brain.weights)
    if not changed or not np.array_equal(np.sign(before), np.sign(brain.weights)):
        raise ValueError("Expected learning on existing connections only")
    if not initial and not np.allclose(brain.social_edges[EDGES].sum(axis=0), budget):
        raise ValueError("Synaptic scaling changed the input budget")
    print("Changed connections", changed, flush=True)
    adapter.save(OUT / "adapter.npz")
    save(brain, OUT / "brain.npz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--initial",
        action="store_true",
        help="Reproduce the original saturation failure",
    )
    train(parser.parse_args().initial)
