"""Tests for cell dynamics, energy constraints and delayed credit assignment."""

from copy import deepcopy

import numpy as np
import pytest

from brain.compartments import CompartmentNeurons
from brain.homeostasis import AdaptiveBrain
from brain.runtime import load, save
from eeg.calibrate import configure


def cells():
    group = CompartmentNeurons(
        np.array([False, True, False, False]), np.random.default_rng(1)
    )
    group.v.fill(-65)
    group.u.fill(-13)
    return group


def test_branches_respond_separately_and_change_somatic_voltage():
    group = cells()
    group.exc[0] = 6
    group.inh[1] = -6
    w = np.zeros((4, 4))
    group.step(np.zeros(4), w)
    assert group.distal[0] > group.distal[2] == group.distal[1]
    assert group.proximal[1] < group.proximal[2] == group.proximal[0]
    assert group.v[0] == group.v[1] == group.v[2]
    group.step(np.zeros(4), w)
    assert group.v[0] > group.v[2] > group.v[1]


def test_axon_delays_sign_and_in_flight_efficacy():
    group = cells()
    w = np.zeros((4, 4))
    w[0, 2], w[1, 2], w[3, 2] = 1, -2, 3
    assert group.step(np.array([120.0, 120.0, 0, 120.0]), w).tolist() == [
        True,
        True,
        False,
        True,
    ]
    assert group.exc[2] == 1 and group.inh[2] == 0
    w.fill(0)
    for t in (2, 3, 4):
        group.step(np.zeros(4), w)
        assert group.inh[2] == pytest.approx(-2 * group.inh_decay ** (t - 2))
        expected = group.exc_decay ** (t - 1) + (3 if t == 4 else 0)
        assert group.exc[2] == pytest.approx(expected)
    assert group.release[3] == 1
    assert not group.terminal_queue.any()


def test_refractory_and_graded_release():
    group = cells()
    group.reserve[0] = 0.225
    w = np.zeros((4, 4))
    w[0, 2] = 4
    pulse = np.array([120.0, 0, 0, 0])
    assert group.step(pulse, w)[0]
    assert group.release[0] == pytest.approx(0.5)
    assert group.exc[2] == pytest.approx(2)
    assert not group.step(pulse, w)[0]
    assert not group.step(pulse, w)[0]
    assert group.step(pulse, w)[0]


def test_energy_is_local_and_controls_firing_and_recovery():
    group = cells()
    w = np.zeros((4, 4))
    group.supply = 0.0
    for _ in range(400):
        group.step(np.array([22.0, 0, 0, 0]), w)
    assert 0 < group.reserve[0] < group.reserve[2] < 1
    group.reserve[0] = 0.01
    depleted = deepcopy(group)
    assert not group.step(np.full(4, 120.0), w)[0]
    group.supply = 1.0
    for _ in range(200):
        group.step(np.zeros(4), w)
        depleted.step(np.zeros(4), w)
    assert group.reserve[0] > depleted.reserve[0]
    assert group.step(np.full(4, 120.0), w)[0]
    assert not depleted.step(np.full(4, 120.0), w)[0]


@pytest.mark.parametrize("version", [2, 3, 4])
def test_checkpoint_continuation_and_trace(tmp_path, version):
    b = AdaptiveBrain(seed=14, version=version)
    d, trace = b.observe(0.9, record=True)
    if version >= 3:
        assert b.cells.terminal_queue.any()
        assert abs(b.cells.reserve[0] - b.cells.reserve[40]) > 1e-4
        for field in ("distal", "proximal", "release", "reserve"):
            assert trace[field].shape == (400, 300)
            assert np.isfinite(trace[field]).all()
    else:
        assert "reserve" not in trace
    file = tmp_path / "brain.npz"
    save(b, file)
    copy = load(file)
    for key in b.cells.checkpoint_fields:
        np.testing.assert_array_equal(getattr(copy.cells, key), getattr(b.cells, key))
    assert b.outcome(d["decision_id"], 0.2) == copy.outcome(d["decision_id"], 0.2)
    a = b.simulate(100, record=True)[1]
    c = copy.simulate(100, record=True)[1]
    for k in a:
        np.testing.assert_array_equal(a[k], c[k])


@pytest.mark.parametrize(
    "version,source",
    [(2, "public"), (3, "unknown"), (3, "personal"), (4, "personal"), (4, "unknown")],
)
def test_reject_incompatible_calibration(tmp_path, version, source):
    profile = tmp_path / "synthetic.npz"
    np.savez(profile, source=source, version=version, decay=[0.8, 0.85])
    with pytest.raises(ValueError):
        configure(AdaptiveBrain(), profile)
