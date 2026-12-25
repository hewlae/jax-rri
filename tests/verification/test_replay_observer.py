import numpy as np

from rri.verification.local import basin_replay
from rri.verification.local.hydraulic import Gates


def test_observer_effect_invalidates_attribution_but_keeps_diagnostics(tmp_path, monkeypatch):
    gates = Gates(tmp_path)
    normal = (np.zeros(1),) * 6
    stages = np.ones((6, 4, 1))
    recorded = (stages, *normal[:3], np.array([-0.0]), *normal[4:])
    monkeypatch.setattr(basin_replay, "_ordinary", lambda *args: normal)
    monkeypatch.setattr(basin_replay, "probe", lambda *args: recorded)

    label = "A_observer_unchanged_1"
    result = basin_replay.checked_probe(gates, label, np.ones(1), .1, None, None, .01, .1)
    np.testing.assert_array_equal(result[0], stages)
    report = gates.finish()
    assert report["failures"] == [label]
    assert report["observations"][label] == {"status": "inconclusive", "affected_outputs": ["ratio"]}


def test_reference_entry_ignores_rejected_updates_and_carries_only_reference_accepts():
    from rri.verification.local.outer_comparison import reference_entries

    attempts = [
        {"volume": np.array([999.]), "rejected": True},
        {"volume": np.array([777.]), "rejected": True},
        {"volume": np.array([3.]), "rejected": False},
        {"volume": np.array([555.]), "rejected": True},
        {"volume": np.array([4.]), "rejected": False},
        {"volume": np.array([5.]), "rejected": False},
    ]
    starts = list(reference_entries(np.array([1.]), attempts))
    np.testing.assert_array_equal(starts, [[1.], [1.], [1.], [3.], [3.], [4.]])
