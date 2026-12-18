from eeg.stage_signal import load_screened
from experiments.cyton_replay import ranks, summarize


def test_bundled_windows_preserve_the_marker_offsets():
    recording = load_screened()
    assert recording.recorded_date is None
    assert len(recording.windows) == recording.total == 11
    assert recording.windows.keys() == recording.ratings.keys()
    for window in recording.windows.values():
        assert window.uv.shape == (8, 2000)
        assert not window.issues()


def test_replay_statistics_pair_only_rated_scenes_and_average_ties():
    assert ranks([2, 0, 0, 3]) == [3, 1.5, 1.5, 4]
    results = {
        index: {"release": level, "changes": int(level > 0), "affect": {"runs": [{}] * 12}}
        for index, level in enumerate([0, 0, 0.1, 0.2])
    }
    ratings = {i: {"distress": n} for i, n in enumerate([3, 3, 5])}
    summary = summarize(results, ratings)
    assert summary["paired_ratings"] == 3
    assert summary["scenes_with_release"] == 2
    assert summary["choices_changed_by_block"] == 2
    assert summary["runs"] == 48
    assert summary["spearman_distress_vs_mean_release"] == 1
    assert summarize(results, {})["spearman_distress_vs_mean_release"] is None
    ratings[2]["distress"] = 3
    assert summarize(results, ratings)["spearman_distress_vs_mean_release"] is None
