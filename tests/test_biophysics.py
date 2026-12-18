"""Numerical, energy and intervention checks on the v4 model."""

from copy import deepcopy

import numpy as np

from brain.biophysics import POOL, TABLE, ConductanceNeurons
from brain.cable import DIAMETER, PARENT, STEPS, advance, kinetics
from brain.homeostasis import AdaptiveBrain
from experiments.carryover import exposure
from experiments.pathway import decide


def pair():
    c = ConductanceNeurons(np.array([False, False]), np.random.default_rng(42))
    c.v[:] = -65
    c.gates[:] = TABLE[550, :3]
    return c


def pulse(steps):
    c = pair()
    c.atp[1] = 0.1
    c.refresh_state()
    table = kinetics(1 / steps)
    assert np.isfinite(table).all() and np.all((table >= 0) & (table <= 1))
    spikes = np.zeros((10, 2), dtype=bool)
    trace = []
    for i in range(len(spikes)):
        advance(
            c.v,
            c.gates,
            c.branches,
            c.axial,
            c.cap,
            c.soma_cap,
            np.full(2, 40.0 if i < 2 else 0.0),
            c.exc,
            c.inh,
            c.reserve,
            table,
            spikes[i],
            c.sodium,
            c.potassium,
            c.peak,
            steps,
        )
        trace.append((c.v[0], c.sodium[0], c.potassium[0]))
    assert np.flatnonzero(spikes[:, 0]).tolist() == [1]
    assert not spikes[:, 1].any()
    return np.array(trace)


def test_pulse_repolarizes_without_reset_and_converges():
    v, na, k = pulse(STEPS).T
    assert v[1] > 20 and na[1] > k[1]
    assert v[4] < -65 and k[4] > na[4]
    np.testing.assert_allclose(v, pulse(2 * STEPS)[:, 0], atol=1.2)


def test_taper_and_local_charge_propagation():
    tips = PARENT >= 0
    assert np.all(DIAMETER[tips] < DIAMETER[PARENT[tips]])
    c = pair()
    c.branches[0, 1] = -40
    c.step(np.zeros(2), np.zeros((2, 2)))
    delta = c.branches[0] - c.branches[1]
    assert delta[1] > delta[0] > delta[3] > 0
    assert c.v[0] > c.v[1]


def test_local_substrate_dependence_and_pump_balance():
    c = pair()
    c.sodium_load[:] = 0.3
    c.oxygen[1] = 0
    before = c.atp.copy()
    c.metabolism()
    assert c.oxidation[0] > 0 == c.oxidation[1]
    assert c.glycolysis[0] == c.glycolysis[1] > 0
    np.testing.assert_allclose(c.sodium_load, 0.3 - 3 * c.pump)
    np.testing.assert_allclose(
        c.atp, before + c.glycolysis + c.oxidation - c.pump - 0.00012
    )
    c.glucose[:] = 0
    c.atp[:] = 0
    c.metabolism()
    assert not (c.oxidation + c.glycolysis + c.pump + c.atp).any()
    c.glucose[0] = 1
    for _ in range(500):
        c.metabolism()
    assert 0 == c.atp[1] < c.atp[0] < POOL
    np.testing.assert_allclose(c.adp + c.atp, POOL)


def test_full_trace_and_proxy_recordings_agree():
    a = AdaptiveBrain()
    b = deepcopy(a)
    s, t = a.simulate(100, distress=0.9, record=True)
    s2, t2 = b.simulate(100, distress=0.9, record="proxy")
    assert t["branches"].shape == (100, 300, 9)
    assert t2.keys() == {"proxy"}
    np.testing.assert_array_equal(s, s2)
    np.testing.assert_allclose(t["proxy"], t2["proxy"], atol=2e-5)
    np.testing.assert_allclose(t["atp"] + t["adp"], POOL)
    for arr in t.values():
        assert np.isfinite(arr).all()


def test_projection_intervention_restores_weights_and_preserves_reward():
    start = AdaptiveBrain(plastic=False)
    intact, a = exposure(start, 0.9, False)
    cut, b = exposure(start, 0.9, True)
    np.testing.assert_array_equal(intact.weights, cut.weights)
    assert intact.error(0.9) == cut.error(0.9) == start.error(0.9)
    assert intact.rng.bit_generator.state == cut.rng.bit_generator.state
    assert not intact.history and not cut.history
    assert a[0] > b[0] and a[1] < b[1]


def test_frozen_probe_does_not_change_trained_state():
    start = AdaptiveBrain()
    state = start.state()
    rng = deepcopy(start.rng.bit_generator.state)
    intact = decide(start, 0.9, False)
    cut = decide(start, 0.9, True)
    assert intact[1] > cut[1]
    assert start.state() == state and start.rng.bit_generator.state == rng
    assert start.plastic and start.pending is None
