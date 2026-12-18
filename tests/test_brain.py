from copy import deepcopy

import numpy as np
import pytest

from brain.circuits import ACTIONS, INHIBITORY, MEMORY, OUTPUT, POPULATIONS
from brain.controller import Controller
from brain.model import Brain


def test_circuit():
    b = Brain()
    assert sum(group.stop - group.start for group in POPULATIONS.values()) == 300
    assert INHIBITORY.sum() == 60
    assert np.all(b.weights[INHIBITORY] <= 0)
    assert np.all(b.weights[~INHIBITORY] >= 0)
    assert not np.diag(b.weights).any()
    assert b.observe(0)[0]["action"] == "listen"
    assert Brain(energy=0.1).observe(0)[0]["action"] == "recharge"


def test_social_ablation_preserves_perception():
    coupled, trace = Brain().observe(1, record=True)
    disconnected, control = Brain(coupling=0).observe(1, record=True)
    social = POPULATIONS["social"]
    np.testing.assert_array_equal(
        trace["spikes"][:, social], control["spikes"][:, social]
    )
    assert coupled["rates_hz"]["affect"] > disconnected["rates_hz"]["affect"]
    assert coupled["action"] == "offer_help" and disconnected["action"] == "listen"
    assert trace["v"].shape == (400, 300)
    assert trace["proxy"].shape == (400,)
    assert np.isfinite(trace["v"]).all()
    assert trace["spikes"].any()


def test_feedback_changes_only_active_selected_connections_and_future_behavior():
    b = Brain()
    b.observe(0.8)
    positive, negative = deepcopy(b), deepcopy(b)
    assert positive.feedback(1)["weight_change"] > 0
    assert negative.feedback(-1)["weight_change"] < 0
    allowed = np.zeros_like(b.weights, dtype=bool)
    allowed[MEMORY, ACTIONS[b.last_action]] = b.eligibility > 0
    changes = positive.weights != b.weights
    assert np.all(allowed[changes]) and np.all(b.weights[changes] > 0)
    # Identical neural state, noise and input after feedback of equal magnitude.
    assert positive.observe(0.2)[0]["action"] == "offer_help"
    assert negative.observe(0.2)[0]["action"] == "listen"
    before = b.weights.copy()
    b.feedback(0)
    np.testing.assert_array_equal(before, b.weights)


def test_set_coupling_rescales_only_the_social_affect_block():
    on = Brain(seed=3)
    toggled = Brain(seed=3)
    toggled.set_coupling(0)
    off = Brain(seed=3, coupling=0)
    social, affect = POPULATIONS["social"], POPULATIONS["affect"]
    np.testing.assert_array_equal(toggled.weights, off.weights)
    assert np.count_nonzero(on.weights[social, affect]) > 0
    assert np.all(toggled.weights[social, affect] == 0)
    untouched = np.ones(on.weights.shape, dtype=bool)
    untouched[social, affect] = False
    half = Brain(seed=3)
    half.set_coupling(0.5)
    np.testing.assert_allclose(
        half.weights[social, affect], on.weights[social, affect] * 0.5
    )
    np.testing.assert_array_equal(half.weights[untouched], on.weights[untouched])
    original = on.weights.copy()
    on.set_coupling(0)
    on.set_coupling(1)
    np.testing.assert_array_equal(on.weights, original)
    with pytest.raises(ValueError):
        on.set_coupling(1.01)
    with pytest.raises(TypeError):
        on.set_coupling(True)


def test_trace_bins_the_last_observe_window():
    brain = Brain(seed=7)
    before = brain.trace()
    assert before["spikes"] == [] and before["duration_ms"] == 0
    assert before["populations"]["affect"] == [80, 140]
    assert len(before["inhibitory"]) == 60
    brain.observe(1)
    traced = brain.trace()
    assert traced["bin_ms"] == 20 and traced["duration_ms"] == 400
    assert traced["window_start_ms"] == 1
    assert len(traced["rates_hz"]["affect"]) == 20
    assert len(traced["rates_hz"]["offer_help"]) == 20
    assert traced["actions"]["recharge"] == [280, 300]
    assert len(traced["spikes"]) == int(brain.last_spikes.sum())
    assert all(0 <= ms < 400 and 0 <= neuron < 300 for ms, neuron in traced["spikes"])
    # Feedback runs a shorter window and must not replace the observe raster.
    brain.feedback(1)
    assert brain.trace() == traced


def test_weights_saved_and_no_stale_feedback(tmp_path):
    path = tmp_path / "test.npy"
    robot = Controller(path)
    first = robot.observe(0)
    second = robot.observe(0.9)
    with pytest.raises(ValueError):
        robot.feedback(first["decision_id"], 1)
    robot.feedback(second["decision_id"], -1)
    with pytest.raises(ValueError):
        robot.feedback(second["decision_id"], -1)
    recovered = Controller(path)
    np.testing.assert_array_equal(robot.brain.weights, recovered.brain.weights)
    assert (
        recovered.brain.weights[MEMORY, OUTPUT] != Brain().weights[MEMORY, OUTPUT]
    ).any()
    assert not recovered.state()["feedback_pending"]
