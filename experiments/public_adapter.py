"""Frozen participant holdout, matched noise and a separate action probe."""

import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from brain.homeostasis import AFFECT
from brain.runtime import Runtime, load
from eeg.adapter import BANKS, DURATION, Adapter
from eeg.learn import OUT, dataset, initialize
from eeg.replay import PublicReplay

SEEDS = (101, 102, 103)
ARMS = ("decay_only", "untrained", "trained", "shuffled")


def evaluate_seed(seed):
    index, z, y = dataset()
    mask = index[:, 0] > 9
    index, z, y = index[mask], z[mask], y[mask]
    adapter = Adapter.load(OUT / "adapter.npz")
    before = initialize()
    after = load(OUT / "brain.npz")
    delta = after.weights - before.weights
    if not np.any(delta) or not np.array_equal(before.weights == 0, after.weights == 0):
        raise ValueError("Expected updated weights with the same connectivity")
    predictions = np.array([adapter.predict(row) for row in z])
    rng = np.random.default_rng(seed)
    mixed = np.concatenate(
        [rng.permutation(np.flatnonzero(index[:, 0] == s)) for s in (10, 11, 12)]
    )
    trials = []
    for i, (subject, run, second) in enumerate(index):
        trial = {
            "subject": int(subject),
            "run": int(run),
            "second": int(second),
            "seed": seed,
            "shuffled_index": int(mixed[i]),
        }
        noise = int(rng.integers(2**32))
        for arm in ARMS:
            b = deepcopy(before if arm in ("decay_only", "untrained") else after)
            b.plastic = False
            b.rng = np.random.default_rng(noise)
            b.simulate(100)
            if arm == "decay_only":
                spikes, _ = b.simulate(DURATION)
                rates = spikes[:, BANKS].mean(axis=(0, 2)) * 1000
            else:
                _, rates = adapter.present(b, z[mixed[i] if arm == "shuffled" else i])
            metrics = {
                "open_hz": float(rates[0]),
                "closed_hz": float(rates[1]),
                "atp": float(b.cells.atp[AFFECT].mean()),
                "correct": bool((rates[1] > rates[0]) == (run == 2)),
            }
            # No distress target exists in this dataset. Probe one identical
            # synthetic rating with matched noise after the sensory interval.
            if arm in ("trained", "untrained", "shuffled"):
                metrics["action"] = b.observe(0.6)[0]["action"]
            trial[arm] = metrics
        trials.append(trial)
    return trials, {
        "changed_synapses": int(np.count_nonzero(delta)),
        "decoder_mae": float(np.abs(predictions - y).mean()),
        "site_mean_mae": float(np.abs(adapter.center - y).mean()),
    }


def summarize(rows):
    results = {}
    for arm in ARMS:

        def accuracy(subset, arm=arm):
            return float(np.mean([r[arm]["correct"] for r in subset]))

        results[arm] = {
            "accuracy": accuracy(rows),
            "by_subject": {
                s: accuracy([r for r in rows if r["subject"] == s])
                for s in (10, 11, 12)
            },
            "by_seed": {
                seed: accuracy([r for r in rows if r["seed"] == seed]) for seed in SEEDS
            },
            "by_run": {
                run: accuracy([r for r in rows if r["run"] == run]) for run in (1, 2)
            },
        }
    for control in ("untrained", "shuffled"):
        results[control]["choices_different_from_trained"] = sum(
            r[control]["action"] != r["trained"]["action"] for r in rows
        )
    return results


def alpha_baseline():
    # Simple diagnostic comparator. Does not use UBM or the simulated circuit.
    index, _, y = dataset()
    posterior = y[:, 6:8, 1].mean(1)
    train = index[:, 0] <= 9
    threshold = posterior[train].mean()
    return {
        "threshold": float(threshold),
        "accuracy": float(
            np.mean((posterior[~train] > threshold) == (index[~train, 1] == 2))
        ),
    }


def consecutive_turns():
    """Replay the actual robot workflow without wall-clock idle steps."""
    public = PublicReplay()
    rows = []
    with TemporaryDirectory() as tmp:
        runtime = Runtime(Path(tmp) / "robot.npz", replay=public)
        for _ in public.index:
            decision = runtime.call("observe", distress=0.6)
            outcome = runtime.call(
                "outcome", decision_id=decision["decision_id"], after=0.4
            )
            eeg = decision["public_eeg"]
            rows.append(
                {
                    **eeg,
                    "correct": (eeg["prediction"] == "closed") == (eeg["run"] == 2),
                    "action": decision["action"],
                    "reward": outcome["reward"],
                }
            )
        if len(load(runtime.path).history) != len(public.index):
            raise RuntimeError("Missing replay turns")
    return rows


def main():
    with ProcessPoolExecutor(max_workers=len(SEEDS)) as pool:
        results = list(pool.map(evaluate_seed, SEEDS))
    trials = [t for rows, _ in results for t in rows]
    replay = consecutive_turns()
    metrics = {
        "consecutive_accuracy": float(np.mean([r["correct"] for r in replay])),
        **results[0][1],
        "trials": len(trials),
        "posterior_alpha": alpha_baseline(),
        "arms": summarize(trials),
    }
    print(json.dumps(metrics, indent=2))
    (OUT / "report.json").write_text(
        json.dumps(
            {"metrics": metrics, "trials": trials, "consecutive": replay},
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
