"""Verify the display against the model's spikes and secretion, without EEG files."""

import json

import numpy as np
import pytest

from brain.circuits import N
from brain.homeostasis import AdaptiveBrain
from brain.mediator import TAU_MS
from eeg.adapter import BANKS
from mazed.stage_core import Circuit, PartialAdapter, _affect_trace


@pytest.mark.parametrize("release", [0.0, 0.4])
def test_mediator_starts_at_cue_end_and_decays_with_the_receptor_current(release):
    trace = _affect_trace(
        np.zeros((700, N), dtype=bool),
        {"peak": release, "margin_hz": 0.0},
        [1.0] * 4,
    )
    np.testing.assert_array_equal(trace["mediator"][:12], 0)
    np.testing.assert_allclose(
        trace["mediator"][12:], release * np.exp(-np.arange(0, 400, 25) / TAU_MS)
    )


def test_vote_traces_match_displayed_spikes_and_all_trial_summaries():
    circuit = Circuit.__new__(Circuit)
    circuit.brain = AdaptiveBrain(plastic=False)
    circuit.brain.simulate(100)
    circuit.adapter = PartialAdapter(np.zeros((8, 9600)), np.zeros((8, 9600)))
    decision = circuit.vote(np.zeros((4, 16, 192)))
    trace = decision["affect"]
    json.dumps(trace, allow_nan=False)
    assert (trace["bin_ms"], trace["cue_ms"], trace["duration_ms"]) == (25, 300, 700)
    first, mean, runs = trace["first"], trace["mean"], trace["runs"]
    assert [r["seed"] for r in runs] == list(range(101, 113))
    assert trace["release_runs"] == sum(r["release"] > 0 for r in runs)
    assert decision["changes"] == sum(r["action"] != r["blocked"] for r in runs)

    times, cells = np.asarray(decision["spikes"]).T
    for i, key in enumerate(("calm_hz", "distress_hz")):
        counts = np.histogram(times[np.isin(cells, BANKS[i])], np.arange(0, 701, 25))[0]
        np.testing.assert_allclose(first[key], counts / (0.025 * len(BANKS[i])))
        assert np.mean(first[key][:12]) == pytest.approx(runs[0][key])
        assert np.mean(mean[key][:12]) == pytest.approx(decision["rates"][i])
        assert np.mean([r[key] for r in runs]) == pytest.approx(decision["rates"][i])

    calm, distress = decision["rates"]
    assert mean["margin_hz"] == pytest.approx(distress - calm)
    assert first["mediator"][12] == pytest.approx(runs[0]["release"])
    assert mean["mediator"][12] == pytest.approx(decision["release"])
    for view, cost in ((first, runs[0]["atp_cost_mM"]), (mean, decision["atp"])):
        _, before, after, _ = view["atp_mM"]
        assert before - after == pytest.approx(cost)
