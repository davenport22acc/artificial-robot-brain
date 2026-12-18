"""Isolate a social projection and test persistence with no training or reward."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np

from brain.homeostasis import AFFECT, SOCIAL, AdaptiveBrain
from eeg.calibrate import configure


def exposure(start, cue, disconnected):
    brain = deepcopy(start)
    # Keep both the reward coefficient and the direct sensory memory input fixed.
    if disconnected:
        brain.weights[SOCIAL, AFFECT] = 0
    brain.simulate(1000, distress=cue)
    rate = brain.rates["affect"]
    atp = brain.cells.atp[AFFECT].mean()
    # Restore the projection before a common neutral period and decision.
    brain.set_coupling(start.coupling)
    brain.simulate(500, distress=0)
    return brain, np.array([rate, atp, brain.cells.atp[AFFECT].mean()])


def trial(seed, calibration):
    start = AdaptiveBrain(seed=seed, plastic=False)
    if calibration:
        configure(start, calibration)
    start.simulate(500)
    differences = []
    changes = []
    for cue in (0.0, 0.9):
        intact, observed = exposure(start, cue, False)
        cut, control = exposure(start, cue, True)
        differences.append(observed - control)
        # Counterfactual intervention on metabolic state alone. No voltage,
        # conductance, input or random-number changes in the swap.
        swap = deepcopy(intact)
        swap.cells.atp[:] = cut.cells.atp
        swap.cells.sodium_load[:] = cut.cells.sodium_load
        swap.cells.refresh_state()
        actions = [b.observe(0.5)[0]["action"] for b in (intact, cut, swap)]
        changes.append([actions[0] != actions[1], actions[0] != actions[2]])
    return differences[1] - differences[0], changes


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration", type=Path)
    args = parser.parse_args()
    effects, changes = zip(*(trial(seed, args.calibration) for seed in range(300, 310)))
    print("Paired change in affect Hz, ATP mM at offset and ATP mM 500 ms later")
    print("Mean", np.mean(effects, axis=0), "SD", np.std(effects, axis=0))
    print("Action disagreements out of 10, by projection and metabolic swap")
    print("Neutral / high", np.sum(changes, axis=0))
