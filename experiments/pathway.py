"""Frozen decisions with and without the social projection in trained brains."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np

from brain.homeostasis import AFFECT, SOCIAL
from brain.runtime import load


def decide(start, cue, disconnected):
    brain = deepcopy(start)
    brain.plastic = False
    brain.energy, brain.fatigue = 0.85, 0.10
    if disconnected:
        brain.weights[SOCIAL, AFFECT] = 0
    decision, _ = brain.observe(cue)
    return decision["action"], brain.rates["affect"]


def evaluate(folder, effective):
    brains = [load(folder / f"{effective}-0.65-{seed}.npz") for seed in range(200, 210)]
    for cue in (0.1, 0.9):
        results = [(decide(b, cue, False), decide(b, cue, True)) for b in brains]
        print(
            effective,
            "cue",
            cue,
            "correct intact / cut",
            [sum(row[i][0] == effective for row in results) for i in range(2)],
            "choices changed",
            sum(a[0] != b[0] for a, b in results),
            "mean affect difference Hz",
            np.mean([a[1] - b[1] for a, b in results]),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", type=Path, required=True)
    args = parser.parse_args()
    for effective in ("offer_help", "listen"):
        evaluate(args.checkpoints, effective)
