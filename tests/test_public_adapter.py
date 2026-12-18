"""Synthetic fixtures only. The real public-data run is experiments.public_pipeline."""

import numpy as np
import pytest

from brain.circuits import N
from brain.homeostasis import AdaptiveBrain
from brain.runtime import Runtime, load, save
from eeg import learn, replay
from eeg.adapter import BANKS, DURATION, INPUTS, SOURCE, Adapter, teach
from eeg.features import SITES
from eeg.projection import REVISION
from experiments.public_pipeline import check_service


@pytest.fixture
def windows(tmp_path, monkeypatch):
    monkeypatch.setattr(learn, "OUT", tmp_path)
    monkeypatch.setattr(replay, "OUT", tmp_path)
    rng = np.random.default_rng(42)
    data = {
        "source": SOURCE,
        "revision": REVISION,
        "sites": SITES,
        "index": np.array(
            [(s, r, t * 8) for s in range(1, 13) for r in (1, 2) for t in range(7)]
        ),
        "z": rng.normal(size=(168, 8, 192)),
        "target": rng.dirichlet([1, 1, 1], size=(168, 8)),
    }
    np.savez(tmp_path / "windows.npz", **data)
    return data


def test_sensory_input_only(windows, tmp_path):
    z = windows["z"][:4]
    adapter = Adapter.fit(z, windows["target"][:4])
    path = tmp_path / "adapter.npz"
    adapter.save(path)
    restored = Adapter.load(path)
    np.testing.assert_array_equal(restored.predict(z[0]), adapter.predict(z[0]))
    np.testing.assert_allclose(restored.predict(z[0]).sum(1), 1)
    currents = restored.currents(z[0])
    assert currents.shape == (DURATION, N)
    assert np.isin(currents, [0, 90]).all()
    np.testing.assert_array_equal(np.flatnonzero(currents.any(0)), INPUTS)
    brain = AdaptiveBrain()
    before = brain.weights.copy()
    energy = brain.energy
    pre, rates = restored.present(brain, z[0])
    assert pre.shape == (24,) and rates.shape == (2,) and pre.any()
    np.testing.assert_array_equal(before, brain.weights)
    assert brain.energy == energy and not brain.pending and not brain.history
    for invalid in [z[0, :7], np.full((8, 192), np.nan)]:
        with pytest.raises(ValueError):
            restored.present(brain, invalid)
    assert brain.ms == DURATION


def test_sparse_learning_survives_coupling_and_save(tmp_path):
    brain = AdaptiveBrain()
    before = brain.weights.copy()
    pre, rates = np.full(24, 60), np.array([10, 10])
    teach(brain, pre, rates, 1)
    delta = brain.weights - before
    mask = np.zeros_like(delta, dtype=bool)
    mask[np.ix_(INPUTS, BANKS.ravel())] = True
    assert not delta[~mask].any()
    assert delta[:, BANKS[0]].min() < 0 and delta[:, BANKS[1]].max() > 0
    np.testing.assert_array_equal(np.sign(before), np.sign(brain.weights))
    learned = brain.weights.copy()
    brain.set_coupling(0)
    assert not brain.weights[mask].any()
    brain.set_coupling(0.65)
    path = tmp_path / "brain.npz"
    save(brain, path)
    np.testing.assert_array_equal(load(path).weights, learned)
    for invalid in (
        AdaptiveBrain(version=3),
        AdaptiveBrain(plastic=False),
        AdaptiveBrain(coupling=0),
    ):
        with pytest.raises(ValueError):
            teach(invalid, pre, rates, 1)


@pytest.mark.parametrize("key", ["source", "revision", "sites", "index", "target"])
def test_invalid_public_windows_rejected(windows, tmp_path, key):
    if key == "index":
        windows[key][0] = windows[key][1]
    elif key == "target":
        windows[key][0] = 0
    else:
        windows[key] = "unknown"
    np.savez(tmp_path / "windows.npz", **windows)
    with pytest.raises(ValueError):
        learn.dataset()


def test_training_split_and_service(windows, monkeypatch, tmp_path):
    original = learn.fit

    def check_split(brain, z, bands, labels):
        np.testing.assert_array_equal(z, windows["z"][:126])
        np.testing.assert_array_equal(bands, windows["target"][:126])
        np.testing.assert_array_equal(labels, windows["index"][:126, 1] - 1)
        return original(brain, z[::7], bands[::7], labels[::7], epochs=1)

    monkeypatch.setattr(learn, "initialize", AdaptiveBrain)
    monkeypatch.setattr(learn, "fit", check_split)
    learn.train()
    check_service()
    public = replay.PublicReplay()
    assert set(public.index[:, 0]) == {10, 11, 12}
    with pytest.raises(ValueError, match="fresh"):
        Runtime(tmp_path / "brain.npz", replay=public)
    runtime = Runtime(tmp_path / "demo.npz", replay=public)
    result = runtime.call("observe", distress=0.5)
    ms = runtime.brain.ms
    with pytest.raises(ValueError):
        runtime.call("observe", distress=0.5)
    assert runtime.brain.ms == ms
    runtime.call("outcome", decision_id=result["decision_id"], after=None)
    assert load(runtime.path).history[0]["public_eeg"] == result["public_eeg"]
    assert not load(tmp_path / "brain.npz").history
    public.brain.history = [{}] * 42
    with pytest.raises(ValueError, match="All public"):
        public.present()
