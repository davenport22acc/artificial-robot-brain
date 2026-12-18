"""Counterbalanced toy world. Only a second observation enters the controller."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from brain.homeostasis import AdaptiveBrain
from brain.runtime import save
from eeg.calibrate import configure


def run(seed, coupling, effective, calibration=None, checkpoints=None, version=4):
    world = np.random.default_rng(seed + 1000)
    brain = AdaptiveBrain(seed=seed, coupling=coupling, version=version)
    if calibration:
        configure(brain, calibration)
    rows = []
    for phase, n in (("before", 20), ("train", 60), ("after", 20)):
        brain.plastic = phase == "train"
        for high in world.permutation([0, 1] * (n // 2)):
            # Reset physical resources to isolate learning under matched action costs.
            brain.energy, brain.fatigue = 0.85, 0.10
            cue = float(world.uniform(0, 0.2) + 0.8 * high)
            decision, _ = brain.observe(cue)
            action = decision["action"]
            # The environment is scripted. The learner never sees which action works.
            improvement = 0.7 if action == effective else 0
            after = float(
                np.clip(cue * (1 - improvement) + world.normal(0, 0.03), 0, 1)
            )
            result = brain.outcome(decision["decision_id"], after)
            rows.append(
                (phase, high, action, result["reward"], brain.energy, brain.coupling)
            )
        if phase == "train" and checkpoints:
            save(brain, checkpoints / f"{effective}-{coupling}-{seed}.npz")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--calibration", type=Path)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--checkpoints", type=Path)
    p.add_argument("--version", type=int, choices=(2, 3, 4), default=4)
    args = p.parse_args()
    if args.seeds < 1:
        p.error("--seeds must be positive")
    with ProcessPoolExecutor(max_workers=4) as pool:
        for effective in ("offer_help", "listen"):
            for coupling in (0, 0.65):
                worker = partial(
                    run,
                    coupling=coupling,
                    effective=effective,
                    version=args.version,
                    calibration=args.calibration,
                    checkpoints=args.checkpoints,
                )
                trials = list(pool.map(worker, range(200, 200 + args.seeds)))
                for phase in ("before", "train", "after"):
                    for high in (0, 1):
                        rates = [
                            np.mean(
                                [
                                    r[2] == "offer_help"
                                    for r in trial
                                    if r[0] == phase and r[1] == high
                                ]
                            )
                            for trial in trials
                        ]
                        success = [
                            np.mean(
                                [
                                    r[2] == effective
                                    for r in trial
                                    if r[0] == phase and r[1] == high
                                ]
                            )
                            for trial in trials
                        ]
                        print(
                            effective,
                            coupling,
                            phase,
                            "high" if high else "low",
                            f"help {np.mean(rates):.3f} SD {np.std(rates):.3f} effective {np.mean(success):.3f}",
                            flush=True,
                        )
