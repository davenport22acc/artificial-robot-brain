"""Paired wiring check and simulated event recording, with no external services."""

from pathlib import Path

import numpy as np

from brain.model import Brain


def compare(seeds=10):
    print("coupling  distress  help/trials  mean affect (Hz)  mean help cost")
    for coupling in (0, 1):
        for distress in (0, 1):
            states = [
                Brain(seed=i, coupling=coupling).observe(distress)[0]
                for i in range(seeds)
            ]
            count = sum(s["action"] == "offer_help" for s in states)
            affect = np.mean([s["rates_hz"]["affect"] for s in states])
            print(
                f"{coupling:8}  {distress:8}  {count:4}/{seeds:<6}  {affect:16.2f}  {0.04 * count / seeds:14.3f}"
            )


def record(path):
    brain = Brain()
    _, baseline = brain.simulate(1000, record=True)
    decision, cue = brain.observe(0.9, record=True)
    _, recovery = brain.simulate(1600, record=True)
    series = {
        key: np.concatenate([phase[key] for phase in (baseline, cue, recovery)])
        for key in cue
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, **series, cue_onset_ms=1001, cue_offset_ms=1401, action=decision["action"]
    )
    print(f"Recorded {len(series['ms'])} simulated samples to {path}")


if __name__ == "__main__":
    compare()
    record(Path("data/simulated.npz"))
