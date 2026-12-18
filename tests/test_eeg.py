import numpy as np

from brain.homeostasis import AdaptiveBrain
from eeg.calibrate import configure, match
from eeg.features import cyton, runs, spectrum
from eeg.projection import fit


def test_band_order():
    for index, freq in enumerate([6, 10, 20]):
        sig = 10 * np.sin(2 * np.pi * freq * np.arange(2000) / 250)
        bands, rms, _ = spectrum(sig, 250)
        assert np.argmax(bands) == index and bands[index] > 0.99
        assert 7 < rms < 7.2


def test_cyton_rejects_flat_rails_and_gaps(tmp_path):
    path = tmp_path / "test.txt"
    t = np.arange(4000)
    eeg = np.tile((20 * np.cos(t / 4))[:, None], (1, 8))
    eeg[:, 0] = 0
    eeg[:, 1] = 180000
    samples = t % 256
    samples[-100:] += 1
    header = "\n".join(
        [
            "%OpenBCI",
            "%Number of channels = 8",
            "%Sample Rate = 250 Hz",
            "%Cyton",
            "Sample Index," + ",".join(f"EXG Channel {i}" for i in range(8)),
        ]
    )
    np.savetxt(
        path, np.column_stack((samples, eeg)), delimiter=",", header=header, comments=""
    )
    _, valid = cyton(path)
    assert not valid[:, :2].any() and valid[0, 2:].all() and not valid[1].any()
    assert [len(g) for g in runs(np.array([1] * 10 + [0] + [1] * 6))] == [10, 6]


def test_two_stage_training_excludes_test_targets(tmp_path):
    rng = np.random.default_rng(42)
    rows = rng.random((64, 12))
    train, held = rows[:40], rows[40:]
    public = tmp_path / "public.npz"
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    fit(train, held, public, "P7")
    fit(train, held, a, "P7", public)
    fit(train, held * 2, b, "P7", public)
    with np.load(a) as aa, np.load(b) as bb, np.load(public) as base:
        assert not np.array_equal(aa["weights"], base["weights"])
        for key in ("weights", "mean", "scale", "predictions"):
            np.testing.assert_array_equal(aa[key], bb[key])


def test_simulation_interpolation_and_loading(tmp_path):
    library = np.array([[0.2, 0.7, 0.1], [0.1, 0.1, 0.8]])
    grid = np.array([[0.8, 0.85], [0.9, 0.9]])
    result = match(library, library, grid)
    np.testing.assert_allclose(result, grid)
    path = tmp_path / "profile.npz"
    np.savez(
        path,
        version=3,
        source="public",
        decay=grid[1],
        library=library,
        grid=grid,
        weights=np.vstack([np.eye(3), np.zeros(3)]),
        mean=np.zeros(3),
        scale=np.ones(3),
    )
    b = AdaptiveBrain()
    configure(b, path)
    assert b.cells.exc_decay == 0.9
    configure(b, path, library[0])
    assert abs(b.cells.exc_decay - 0.8) < 1e-6
