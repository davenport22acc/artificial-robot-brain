"""Frozen UBM features to pulse currents and a trained, sparse v4 projection."""

from dataclasses import dataclass

import numpy as np

from brain.circuits import INHIBITORY, N
from brain.homeostasis import AFFECT, SOCIAL

from .features import SITES
from .projection import REVISION

SOURCE = "physionet-eegmmidb-1.0.0"
DURATION = 300
# Three excitatory afferents per electrode (theta, alpha, beta). Leave the
# fourth excitatory and the inhibitory cell in each five-cell group alone.
INPUTS = np.arange(N)[SOCIAL].reshape(8, 5)[:, :3].flatten()
posts = np.arange(N)[AFFECT]
BANKS = posts[~INHIBITORY[posts]].reshape(2, 24)
EDGES = np.ix_(INPUTS - SOCIAL.start, BANKS.ravel() - AFFECT.start)
PHASE = np.random.default_rng(42).random(len(INPUTS))


def validate(name, value, shape):
    if np.shape(value) != shape or not np.isfinite(value).all():
        raise ValueError(f"Invalid {name}, expected finite {shape}")


@dataclass
class Adapter:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    center: np.ndarray

    def __post_init__(self):
        validate("mean", self.mean, (192,))
        validate("scale", self.scale, (192,))
        validate("weights", self.weights, (193, 3))
        validate("center", self.center, (8, 3))
        if (
            (self.scale <= 0).any()
            or (self.center < 0).any()
            or (self.center > 1).any()
        ):
            raise ValueError("Invalid feature scaling or band center")

    @classmethod
    def fit(cls, z, bands):
        n = len(z)
        validate("UBM training windows", z, (n, 8, 192))
        validate("training targets", bands, (n, 8, 3))
        if not n or (bands < 0).any() or not np.allclose(bands.sum(-1), 1):
            raise ValueError("Expected normalized training spectra")
        flat = z.reshape(-1, 192).astype(float)
        mean = flat.mean(0)
        scale = np.maximum(flat.std(0), 1e-6)
        x = (flat - mean) / scale
        # Share the ridge decoder across sites. The intercept is unpenalized.
        y = bands.reshape(-1, 3)
        w = np.linalg.solve(x.T @ x + len(x) * 0.1 * np.eye(192), x.T @ y)
        return cls(mean, scale, np.vstack((w, y.mean(0))), bands.mean(0))

    def predict(self, embedding):
        validate("eight-site UBM embedding", embedding, (8, 192))
        x = (embedding - self.mean) / self.scale
        y = np.clip(x @ self.weights[:-1] + self.weights[-1], 0, 1)
        return y / np.maximum(y.sum(1, keepdims=True), 1e-12)

    def currents(self, embedding):
        fractions = self.predict(embedding)
        hz = np.clip(40 + 120 * (fractions - self.center).ravel(), 5, 75)
        return pulse_currents(hz)

    def present(self, brain, embedding):
        """One compressed sensory presentation. No rating, reward or action label."""
        if brain.version != 4 or brain.pending:
            raise ValueError("Present EEG to an idle v4 brain between turns")
        spikes, _ = brain.simulate(DURATION, stimulus=self.currents(embedding))
        pre = spikes[:, INPUTS].mean(0) * 1000
        rates = spikes[:, BANKS].mean(axis=(0, 2)) * 1000
        return pre, rates

    def save(self, path):
        np.savez_compressed(
            path, source=SOURCE, sites=SITES, revision=REVISION, schema=1, **vars(self)
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            validate_header(data)
            if int(data["schema"]) != 1:
                raise ValueError("Incompatible adapter schema")
            return cls(**{name: data[name] for name in cls.__annotations__})


def validate_header(data):
    if (
        str(data["source"]) != SOURCE
        or str(data["revision"]) != REVISION
        or not np.array_equal(data["sites"], SITES)
    ):
        raise ValueError(
            "Expected public EEGMMIDB, pinned UBM Tiny and Mark IV site order"
        )


def pulse_currents(hz):
    validate("pulse rates", hz, (24,))
    if np.any((hz < 0) | (hz > 1000)):
        raise ValueError("Invalid pulse rate")
    ticks = np.arange(DURATION + 1)[:, None]
    pulses = np.diff(np.floor(ticks * hz / 1000 + PHASE), axis=0)
    current = np.zeros((DURATION, N))
    current[:, INPUTS] = 90 * pulses
    return current


def teach(brain, pre, rates, closed):
    """Eye-state training. The second bank represents closed eyes."""
    teach_banks(brain, pre, rates, closed)


def teach_banks(brain, pre, rates, target):
    """Local, supervised delta update on existing excitatory edges only."""
    if brain.version != 4 or brain.pending or not brain.plastic or brain.coupling <= 0:
        raise ValueError("Training requires an idle plastic v4 brain with coupling")
    validate("afferent spikes", pre, (24,))
    validate("bank rates", rates, (2,))
    if target not in (0, 1):
        raise ValueError("Expected binary bank target")
    # Positive margins represent the second bank. Use measured spikes rather
    # than requested pulse rates to allow transmission failures.
    error = (2 * int(target) - 1) - np.clip((rates[1] - rates[0]) / 12, -1, 1)
    activity = np.clip((pre - 40) / 30, -1, 1)
    delta = 0.08 * error * np.outer(activity, np.repeat([-1, 1], 24))
    w = brain.social_edges[EDGES]
    brain.social_edges[EDGES] = np.where(w > 0, np.clip(w + delta, 0.2, 6.2), 0)
    # Store pre-coupling efficacy so later coupling changes preserve learning.
    brain.set_coupling(brain.coupling)
