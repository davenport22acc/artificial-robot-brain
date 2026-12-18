"""Fit synaptic decay factors to frozen-encoder predictions using a simulation grid."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from brain.homeostasis import AdaptiveBrain

from .features import spectrum

DEFAULT = (0.82, 0.88)
GRID = [DEFAULT] + [
    pair for pair in product((0.72, 0.82, 0.89), (0.80, 0.88, 0.93)) if pair != DEFAULT
]


def match(predictions, library, grid):
    # Interpolate among the simulated profiles instead of quantizing every window.
    distance = ((np.atleast_2d(predictions)[:, None, :] - library) ** 2).mean(axis=-1)
    logits = -distance / 0.005
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    return (weights / weights.sum(axis=1, keepdims=True)) @ grid


def configure(brain, path, embedding=None):
    """Use a fixed calibration or condition dynamics on one new UBM window."""
    with np.load(path, allow_pickle=False) as data:
        if embedding is None:
            decay = data["decay"]
        else:
            if (
                np.shape(embedding) != data["mean"].shape
                or not np.isfinite(embedding).all()
            ):
                raise ValueError("Expected one finite pooled UBM embedding")
            z = (embedding - data["mean"]) / data["scale"]
            estimate = np.clip(np.r_[z, 1.0] @ data["weights"], 0, 1)
            decay = match(estimate, data["library"], data["grid"])[0]
        if decay.shape != (2,) or not np.all((decay > 0) & (decay < 1)):
            raise ValueError("Invalid synaptic decay factors")
        brain.cells.exc_decay, brain.cells.inh_decay = map(float, decay)


def profile(seed, decay):
    brain = AdaptiveBrain(seed=seed)
    brain.cells.exc_decay, brain.cells.inh_decay = decay
    brain.simulate(1000)
    _, trace = brain.simulate(8000, record=True)
    return spectrum(trace["proxy"].astype(float), 1000)[0]


def calibrate(folder):
    library = np.array([[profile(seed, d) for seed in (2, 7)] for d in GRID]).mean(1)
    for stage in ("public", "personal"):
        path = folder / f"{stage}.npz"
        if stage == "personal" and not path.exists():
            break
        with np.load(path, allow_pickle=False) as data:
            # Select with training predictions only, then evaluate on an unseen noise seed.
            decay = match(data["predictions"], library, GRID).mean(0)
            measured = profile(31, decay)
            baseline = profile(31, DEFAULT)
            error = np.mean(abs(measured - data["test_target"]))
            base_error = np.mean(abs(baseline - data["test_target"]))
            print(
                stage,
                decay,
                "held-out profile MAE",
                error,
                "default",
                base_error,
                flush=True,
            )
            np.savez(
                folder / f"{stage}_circuit.npz",
                **data,
                decay=decay,
                grid=GRID,
                library=library,
                profile_mae=error,
                default_mae=base_error,
            )


def compare(folder):
    """Fixed-seed sensitivity check against the same held-out profile."""
    with np.load(folder / "personal_circuit.npz", allow_pickle=False) as d:
        target = d["test_target"]
        personal = d["decay"]
    with np.load(folder / "public_circuit.npz", allow_pickle=False) as d:
        public = d["decay"]
    for name, pair in (
        ("default", DEFAULT),
        ("public", public),
        ("personal", personal),
    ):
        errors = [np.mean(abs(profile(seed, pair) - target)) for seed in range(31, 41)]
        print(name, "MAE", np.mean(errors), "SD", np.std(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/training"))
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    calibrate(args.out)
    if args.compare:
        compare(args.out)
