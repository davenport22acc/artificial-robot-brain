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
        if int(data.get("version", 2)) != brain.version:
            raise ValueError("Calibration and neuron model versions must match")
        if brain.version >= 3 and str(data.get("source", "")) != "public":
            raise ValueError("V3 and V4 require a public EEG calibration")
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


def profile(seed, decay, version=4):
    brain = AdaptiveBrain(seed=seed, version=version)
    brain.cells.exc_decay, brain.cells.inh_decay = decay
    brain.simulate(1000)
    _, trace = brain.simulate(8000, record="proxy" if version == 4 else True)
    return spectrum(trace["proxy"].astype(float), 1000)[0]


def calibrate(folder, version=4, personal=False):
    if personal and version != 2:
        raise ValueError(
            "Personal calibration is available only in the legacy v2 pipeline"
        )
    library = np.array(
        [[profile(seed, d, version) for seed in (2, 7)] for d in GRID]
    ).mean(1)
    for stage in ("public", "personal") if personal else ("public",):
        path = folder / f"{stage}.npz"
        if stage == "personal" and not path.exists():
            break
        with np.load(path, allow_pickle=False) as data:
            if version >= 3 and str(data.get("source", "")) != "public":
                raise ValueError("Regenerate the public projection with eeg.train")
            # Select with training predictions only, then evaluate on an unseen noise seed.
            decay = match(data["predictions"], library, GRID).mean(0)
            measured = profile(31, decay, version)
            baseline = profile(31, DEFAULT, version)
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
                version=version,
                decay=decay,
                grid=GRID,
                library=library,
                profile_mae=error,
                default_mae=base_error,
            )


def compare(folder, version=4, personal=False):
    """Fixed-seed sensitivity check against the same held-out profile."""
    with np.load(folder / "public_circuit.npz", allow_pickle=False) as d:
        target = d["test_target"]
        pairs = {"default": DEFAULT, "public": d["decay"]}
    if personal:
        if version != 2:
            raise ValueError("Personal comparison requires the legacy v2 pipeline")
        with np.load(folder / "personal_circuit.npz", allow_pickle=False) as d:
            target = d["test_target"]
            pairs["personal"] = d["decay"]
    for name, pair in pairs.items():
        errors = [
            np.mean(abs(profile(seed, pair, version) - target))
            for seed in range(31, 41)
        ]
        print(name, "MAE", np.mean(errors), "SD", np.std(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/public-v4"))
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--version", type=int, choices=(2, 3, 4), default=4)
    parser.add_argument(
        "--personal",
        action="store_true",
        help="Explicit opt-in for archived v2 sessions only",
    )
    args = parser.parse_args()
    calibrate(args.out, args.version, args.personal)
    if args.compare:
        compare(args.out, args.version, args.personal)
