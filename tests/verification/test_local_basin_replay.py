import jax
import numpy as np

from rri.domain import Edges, Graph, Parameters
from rri.runtime import configure_jax
from rri.solver import river_depth, river_rates
from rri.verification.local.basin_replay import check_same_state, probe
from rri.verification.local.hydraulic import Gates


COORDS = np.array([[2, 3], [2, 4]])
EPSILON = .01
MINIMUM = .1


def _river():
    configure_jax()
    zero = np.zeros(2)
    outlet = np.array([False, True])
    edges = Edges(np.array([0]), np.array([1]), np.array([40.0]), np.array([2.0]), np.array([False]))
    graph = Graph(np.array([10.0, 9.0]), outlet, edges, np.arange(2), outlet, edges,
                  zero, zero, np.full(2, 40.0), np.array([80.0, 100.0]), 100.0)
    params = Parameters(zero, np.full(2, 0.04), zero, zero, zero, zero, zero, zero, zero)
    return graph, params


def _attempt(volume, dt, graph, params, *, rejected):
    stage, updated, verr, herr, ratio, _, _ = jax.device_get(probe(volume, dt, graph, params, EPSILON, MINIMUM))
    if dt == MINIMUM:
        integration = (6 * dt) * np.asarray(river_rates(updated, params, graph)[1])
    else:
        integration = dt * stage[:, 3].sum(axis=0)
    return dict(dt=dt, rejected=rejected, stage=stage.copy(), volume=updated, volume_error=verr,
                depth_error=herr, ratio=ratio, time_integral_times_six=integration)


def test_same_state_checks_all_trials_from_independent_reference_starts(tmp_path):
    graph, params = _river()
    volume = np.array([50.0, 15.0])
    reference = [
        _attempt(volume, .5, graph, params, rejected=True),
        _attempt(volume, MINIMUM, graph, params, rejected=False),
        _attempt(np.array([70.0, 29.0]), .25, graph, params, rejected=False),
    ]
    gates = Gates(tmp_path)
    check_same_state(gates, reference, graph, params, COORDS, epsilon=EPSILON, minimum=MINIMUM)
    report = gates.finish()

    expected_shapes = {
        "A_trial_start_stage_volume": (3, 6, 2),
        "A_trial_start_stage_depth": (3, 6, 2),
        "A_trial_start_stage_net_rate": (3, 6, 2),
        "A_trial_start_stage_flow": (3, 6, 2),
        "A_trial_start_updated_volume": (3, 2),
        "A_trial_start_volume_error": (3, 2),
        "A_trial_start_depth_error": (3, 2),
        "A_trial_start_ratio": (3,),
        "A_trial_start_reported_flow": (3, 2),
        "A_recorded_stage_depth": (3, 6, 2),
        "A_recorded_stage_net_rate": (3, 6, 2),
        "A_recorded_stage_flow": (3, 6, 2),
    }
    assert report["failures"] == []
    observers = {f"A_observer_unchanged_{i}" for i in range(1, 4)}
    assert report["checks"].keys() == expected_shapes.keys() | observers
    with np.load(tmp_path / "comparison-arrays.npz", allow_pickle=False) as arrays:
        for label, shape in expected_shapes.items():
            assert report["checks"][label]["count"] == np.prod(shape)
            assert arrays[f"{label}_jax"].shape == arrays[f"{label}_fortran"].shape == shape
        starts = arrays["A_trial_start_stage_volume_jax"][:, 0]
        np.testing.assert_array_equal(starts, [row["stage"][0, 0] for row in reference])
        assert not np.allclose(starts[1], reference[0]["volume"])
        assert not np.allclose(starts[2], reference[1]["volume"])


def test_same_state_reports_failure_locations_and_uses_recorded_stage_volumes(tmp_path):
    graph, params = _river()
    volume = np.array([50.0, 15.0])
    rejected = _attempt(volume, .5, graph, params, rejected=True)
    retry = _attempt(volume, MINIMUM, graph, params, rejected=False)
    altered = rejected["stage"][3]
    altered[0, 0] += 1.0
    altered[1] = river_depth(altered[0], graph)
    altered[2], altered[3] = river_rates(altered[0], params, graph)
    retry["stage"][1, 2, 1] += 0.25
    retry["volume"] = retry["volume"] + [0, 0.75]
    retry["ratio"] = retry["ratio"] + 0.01

    gates = Gates(tmp_path)
    check_same_state(gates, [rejected, retry], graph, params, COORDS, epsilon=EPSILON, minimum=MINIMUM)
    report = gates.finish()
    checks = report["checks"]

    assert set(report["failures"]) == {
        "A_trial_start_stage_volume", "A_trial_start_stage_depth", "A_trial_start_stage_net_rate",
        "A_trial_start_stage_flow", "A_trial_start_updated_volume", "A_trial_start_ratio",
        "A_recorded_stage_net_rate",
    }
    point = checks["A_trial_start_stage_volume"]["first_failure"]
    assert point["index_1based"] == [1, 4, 1]
    assert point["cell_1based"] == [2, 3]
    assert point["absolute_difference"] == 1.0

    direct = checks["A_recorded_stage_net_rate"]
    assert direct["failed_count"] == 1
    assert direct["all_failed_indices_1based"] == [[2, 2, 2]]
    point = direct["first_failure"]
    assert point["cell_1based"] == [2, 4]
    assert np.isclose(point["absolute_difference"], 0.25)
    assert checks["A_trial_start_updated_volume"]["first_failure"]["index_1based"] == [2, 2]
    assert checks["A_trial_start_ratio"]["first_failure"]["index_1based"] == [2]
    assert checks["A_trial_start_ratio"]["first_failure"]["cell_1based"] is None


def test_nonfinite_stage_flow_fails_both_gates_at_trial_stage_and_cell(tmp_path):
    graph, params = _river()
    volume = np.array([50.0, 15.0])
    reference = [
        _attempt(volume, .5, graph, params, rejected=True),
        _attempt(volume, MINIMUM, graph, params, rejected=False),
    ]
    reference[1]["stage"][3, 3, 1] = np.nan

    gates = Gates(tmp_path)
    check_same_state(gates, reference, graph, params, COORDS, epsilon=EPSILON, minimum=MINIMUM)
    report = gates.finish()
    assert report["failures"] == ["A_trial_start_stage_flow", "A_recorded_stage_flow"]
    for name in report["failures"]:
        problem = report["checks"][name]
        assert problem["passed"] is False
        assert problem["fortran_nonfinite_indices_0based"] == [[1, 3, 1]]
        assert problem["jax_nonfinite_indices_0based"] == []
