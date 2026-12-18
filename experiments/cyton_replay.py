"""Report session-level agreement with self-ratings locally, without speech or training."""

import asyncio
import json
import os
from pathlib import Path
from statistics import correlation

from eeg.stage_signal import load_screened, load_session
from mazed.stage_core import Circuit, EncoderProcess


def ranks(values):
    """Average one-based ranks, including ties at zero release."""
    ordered = sorted(values)
    ranks_by_value = {}
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and ordered[end] == ordered[start]:
            end += 1
        ranks_by_value[ordered[start]] = (start + 1 + end) / 2
        start = end
    return [ranks_by_value[x] for x in values]


def summarize(results, ratings):
    pairs = [
        (r["release"], ratings[i]["distress"])
        for i, r in results.items()
        if i in ratings
    ]
    rho = None
    if pairs:
        x, y = zip(*pairs)
        if len(set(x)) > 1 and len(set(y)) > 1:
            rho = correlation(ranks(x), ranks(y))
    return {
        "screened_scenes": len(results),
        "paired_ratings": len(pairs),
        "scenes_with_release": sum(r["release"] > 0 for r in results.values()),
        "runs": sum(len(r["affect"]["runs"]) for r in results.values()),
        "choices_changed_by_block": sum(r["changes"] for r in results.values()),
        "spearman_distress_vs_mean_release": rho,
    }


async def evaluate(folder):
    recording = load_session(folder) if folder else load_screened()
    if not recording.windows:
        raise ValueError("No screened windows in this session.")
    circuit = Circuit()
    encoder = EncoderProcess()
    results = {}
    try:
        await encoder.start()
        for trial, window in recording.windows.items():
            tokens = await encoder.encode(window)
            results[trial] = circuit.vote(tokens)
    finally:
        await encoder.close()
    return {"input_scenes": recording.total, **summarize(results, recording.ratings)}


if __name__ == "__main__":
    folder = os.getenv("EEG_DEMO_SESSION")
    report = asyncio.run(evaluate(Path(folder) if folder else None))
    print(json.dumps(report, indent=2, allow_nan=False))
