"""Train one demo brain, then freeze it with a full battery for the stage."""

import argparse
from pathlib import Path

import numpy as np

from brain.homeostasis import AdaptiveBrain
from brain.runtime import save


def train(seed, coupling, effective, rounds):
    world = np.random.default_rng(seed + 1000)
    brain = AdaptiveBrain(seed=seed, coupling=coupling, version=4)
    for high in world.permutation([0, 1] * (rounds // 2)):
        brain.energy, brain.fatigue = 0.85, 0.10
        cue = float(world.uniform(0, 0.2) + 0.8 * high)
        decision, _ = brain.observe(cue)
        improvement = 0.7 if decision["action"] == effective else 0
        after = float(np.clip(cue * (1 - improvement) + world.normal(0, 0.03), 0, 1))
        brain.outcome(decision["decision_id"], after)
    brain.energy, brain.fatigue = 0.85, 0.10
    brain.plastic = False
    brain.pending = None
    brain.eligibility = None
    brain.set_coupling(coupling)
    return brain


def probe(brain, cue, n=8):
    actions = []
    for _ in range(n):
        twin_energy, twin_fatigue = brain.energy, brain.fatigue
        decision, _ = brain.observe(cue)
        actions.append(decision["action"])
        brain.outcome(decision["decision_id"], None)
        brain.energy, brain.fatigue = twin_energy, twin_fatigue
    return actions


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/stage.npz"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--coupling", type=float, default=0.65)
    parser.add_argument("--effective", choices=("offer_help", "listen"), default="offer_help")
    parser.add_argument("--rounds", type=int, default=60)
    args = parser.parse_args()
    if args.rounds < 2 or args.rounds % 2:
        parser.error("--rounds must be an even number of at least 2")
    brain = train(args.seed, args.coupling, args.effective, args.rounds)
    save(brain, args.out)
    high = probe(brain, 0.8)
    low = probe(brain, 0.2)
    print(f"saved {args.out} episodes={len(brain.history)} plastic={brain.plastic}")
    print("high", high)
    print("low", low)
