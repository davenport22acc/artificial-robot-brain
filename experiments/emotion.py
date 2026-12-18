"""Evaluate the frozen public emotion checkpoint. Write aggregate results only."""

import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from brain.controller import GUIDANCE
from brain.mediator import concentration, respond, secrete
from brain.runtime import load, save
from eeg.emotion import TRAIN, EmotionAdapter, paired_ridge, split
from eeg.emotion_data import COMMIT, NAMES, OUT
from eeg.learn import initialize

SEEDS = (101, 102, 103)


def trial(before, after, adapter, tokens, seed):
    brain = deepcopy(after)
    control = deepcopy(before)
    for model in (brain, control):
        model.rng = np.random.default_rng(seed)
    _, old = adapter.present(control, tokens)
    _, rates = adapter.present(brain, tokens)
    signal = secrete(brain, rates)
    # Both arms have the exact same stochastic state and ATP expenditure.
    twin = deepcopy(brain)
    action = respond(brain, signal)
    blocked = respond(twin, signal, blocked=True)
    return {
        "original_margin_hz": float(old[1] - old[0]),
        "margin_hz": signal["margin_hz"],
        "released": signal["released"],
        "atp_cost_mM": signal["atp_cost_mM"],
        "remaining": concentration(brain),
        "help": action == "offer_help",
        "blocked_help": blocked == "offer_help",
        "changed": action != blocked,
    }


def evaluate_seed(seed):
    _, (z, _) = split()
    before = initialize()
    after = load(OUT / "brain.npz")
    adapter = EmotionAdapter.load(OUT / "adapter.npz")
    for brain in (before, after):
        brain.plastic = False
        brain.simulate(100)
    rng = np.random.default_rng(seed)
    rows = []
    for group in z:
        noise = rng.integers(2**32)
        rows.append([trial(before, after, adapter, tokens, noise) for tokens in group])
    return rows


def compare(scores, reference="calm"):
    """Predefined positive threshold, one result per person and condition."""
    delta = scores[:, 1] - scores[:, 0]
    wins = int((delta > 0).sum())
    n = int(np.count_nonzero(delta))
    k = min(wins, n - wins)
    p = min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2**n)
    return {
        "accuracy": float(((scores[:, 0] <= 0).mean() + (scores[:, 1] > 0).mean()) / 2),
        f"pain_above_{reference}": wins,
        "ties": len(delta) - n,
        "two_sided_sign_p": p,
    }


def summarize(rows, z, train_amp, test_amp, adapter):
    # Average repeats within participants before comparing conditions.
    metrics = {
        key: np.array(
            [[[r[key] for r in group] for group in seed] for seed in rows], dtype=float
        ).mean(0)
        for key in rows[0][0][0]
    }
    mu, w = paired_ridge(train_amp[:, :2])

    # Diagnostic added after inspecting adapter accuracy. Rotate intact UBM
    # windows within each clip, retaining each site's mean and variance.
    def score(shift):
        return np.array(
            [
                [adapter.scores(np.roll(x, shift, axis=1)).mean() for x in group]
                for group in z
            ]
        )

    adapter_scores = score(0)
    report = {
        "dataset_commit": COMMIT,
        "balanced": adapter.balanced,
        "train_participants": TRAIN,
        "test_participants": len(z),
        "simulation_seeds": SEEDS,
        "changed_synapses": int(
            np.count_nonzero(load(OUT / "brain.npz").weights != initialize().weights)
        ),
        "amplitude_only": compare((test_amp - mu) @ w),
        "adapter_only": compare(adapter_scores),
        "adapter_rotated_8s": compare(score(16)),
        "adapter_rotated_16s": compare(score(32)),
        "pain_vs_fear": compare(metrics["margin_hz"][:, [2, 1]], "fear"),
        "pain_vs_sadness": compare(metrics["margin_hz"][:, [3, 1]], "sadness"),
        "original_synapses": compare(metrics["original_margin_hz"]),
        "learned_synapses": compare(metrics["margin_hz"]),
        "mean_by_condition": {
            name: {k: float(v[:, i].mean()) for k, v in metrics.items()}
            for i, name in enumerate(NAMES)
        },
        "decisions_changed": sum(
            int(r["changed"]) for seed in rows for group in seed for r in group
        ),
        "decisions_total": len(rows) * len(z) * len(NAMES),
    }
    for key in ("margin_hz", "released", "help"):
        x = metrics[key]
        diff = x[:, 1] - x[:, 0]
        rng = np.random.default_rng(42)
        samples = rng.choice(diff, size=(10000, len(diff))).mean(1)
        report[key + "_pain_minus_calm"] = {
            "mean": float(diff.mean()),
            "participant_bootstrap_95": np.quantile(samples, [0.025, 0.975]).tolist(),
        }
    return report


def consecutive(adapter, z):
    # No condition label or fabricated reward enters a turn. Save and restore
    # once halfway through replay, including the decaying mediator.
    brain = load(OUT / "brain.npz")
    order = np.random.default_rng(74).permutation(z.reshape(-1, *z.shape[2:]))
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "checkpoint.npz"
        for i, tokens in enumerate(order):
            _, rates = adapter.present(brain, tokens)
            signal = secrete(brain, rates)
            action = respond(brain, signal)
            if not GUIDANCE[action]:
                raise RuntimeError("Missing voice guidance")
            event = brain.outcome(brain.pending["decision_id"], None)
            if event["reward"] is not None:
                raise RuntimeError("Unexpected reward")
            if i == len(order) // 2 - 1:
                save(brain, path)
                before = concentration(brain)
                brain = load(path)
                if concentration(brain) != before:
                    raise RuntimeError("Mediator failed to restore")
    return {
        "turns": len(brain.history),
        "actions": {a: sum(h["action"] == a for h in brain.history) for a in GUIDANCE},
    }


def main():
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(evaluate_seed, SEEDS))
    (_, train_amp), (z, test_amp) = split()
    adapter = EmotionAdapter.load(OUT / "adapter.npz")
    report = summarize(rows, z, train_amp, test_amp, adapter)
    report["continuous_replay"] = consecutive(adapter, z)
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    (OUT / "report.json").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
