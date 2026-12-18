"""Synthetic fixtures only. Public recordings stay outside the test suite."""

from copy import deepcopy

import numpy as np
import pytest

from brain.homeostasis import AFFECT, AdaptiveBrain
from brain.mediator import MAX_COST, TAU_MS, concentration, respond, secrete
from brain.runtime import load, save
from eeg.emotion import SHAPE, EmotionAdapter, check_header
from eeg.emotion_data import COMMIT, CONDITIONS, SITES
from eeg.projection import REVISION
from experiments.emotion import compare, trial


def test_paired_ubm_projection_and_matched_control(tmp_path):
    pairs = np.random.default_rng(42).normal(size=(4, 2, *SHAPE))
    pairs[:, 1] += 2
    adapter = EmotionAdapter.fit(pairs)
    path = tmp_path / "adapter.npz"
    adapter.save(path)
    restored = EmotionAdapter.load(path)
    a, b = pairs[0]
    np.testing.assert_array_equal(restored.scores(a), adapter.scores(a))
    assert restored.scores(a).shape == (8, 3)
    assert np.mean(restored.scores(b)[:, 0]) > np.mean(restored.scores(a)[:, 0])
    with pytest.raises(ValueError):
        restored.scores(a[:7])
    for x in (a, b):
        hz = restored.frequencies(x).reshape(4, 2, 3)
        np.testing.assert_allclose(hz.sum(1), 80)
        assert np.min(hz) >= 8 and np.max(hz) <= 72
    original = AdaptiveBrain()
    result = trial(original, original, restored, b, 13)
    assert result["margin_hz"] == result["original_margin_hz"]
    assert original.ms == 0 and not original.pending


def test_header():
    header = {
        "source": COMMIT,
        "sites": SITES,
        "conditions": CONDITIONS,
        "revision": REVISION,
    }
    check_header(header)
    for k in header:
        with pytest.raises(ValueError):
            check_header({**header, k: "mismatch"})


def test_secretion_cost_and_persistence(tmp_path):
    brain = AdaptiveBrain()
    before = brain.cells.atp.copy()
    signal = secrete(brain, [0, 12])
    assert 0 < signal["released"] < 1
    assert 0 < signal["atp_cost_mM"] <= MAX_COST
    np.testing.assert_allclose(
        before[AFFECT] - brain.cells.atp[AFFECT], signal["atp_cost_mM"]
    )
    np.testing.assert_array_equal(
        before[: AFFECT.start], brain.cells.atp[: AFFECT.start]
    )
    blocked = deepcopy(brain)
    respond(brain, signal)
    respond(blocked, signal, blocked=True)
    assert concentration(brain) == pytest.approx(signal["peak"] * np.exp(-400 / TAU_MS))
    assert concentration(brain) == concentration(blocked)
    assert brain.rates["modulation"] > blocked.rates["modulation"]
    assert brain.pending["before"] == 0 and blocked.pending["before"] == 0
    with pytest.raises(ValueError):
        secrete(brain, [0, 1])
    brain.outcome(brain.pending["decision_id"], None)
    path = tmp_path / "brain.npz"
    save(brain, path)
    restored = load(path)
    assert concentration(restored) == concentration(brain)
    restored.idle(100)
    assert 0 < concentration(restored) < concentration(brain)
    second = secrete(restored, [0, 100])
    assert second["peak"] <= 1 and second["released"] < 1
    with pytest.raises(ValueError):
        respond(restored, signal)


def test_no_release_no_intervention_and_low_reserve():
    brain = AdaptiveBrain()
    with pytest.raises(ValueError):
        secrete(brain, [1, np.nan])
    signal = secrete(brain, [20, 10])
    assert signal["released"] == signal["atp_cost_mM"] == 0
    twin = deepcopy(brain)
    assert respond(brain, signal) == respond(twin, signal, blocked=True)
    np.testing.assert_array_equal(brain.cells.atp, twin.cells.atp)
    limited = AdaptiveBrain()
    limited.cells.atp[:] = 0.001
    secrete(limited, [0, 100])
    assert np.all(limited.cells.atp > 0)


def test_paired_summary_counts_people_once():
    result = compare(np.array([[-2, 1], [-1, 0], [1, 1], [2, 1]]))
    assert result["accuracy"] == 5 / 8
    assert result["pain_above_calm"] == 2
    assert result["ties"] == 1
    assert result["two_sided_sign_p"] == 1
