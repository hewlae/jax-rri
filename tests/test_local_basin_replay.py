import jax
import numpy as np

from rri.domain import Edges, Graph, Parameters
from rri.runtime import configure_jax
from rri.solver import river_depth, river_rates
from rri.verification.local.basin_replay import probe, same_state_replay


def _river():
    zero = np.zeros(2)
    outlet = np.array([False, True])
    edges = Edges(np.array([0]), np.array([1]), np.array([40.0]), np.array([2.0]), np.array([False]))
    graph = Graph(np.array([10.0, 9.0]), outlet, edges, np.arange(2), outlet, edges,
                  zero, zero, np.full(2, 40.0), np.array([80.0, 100.0]), 100.0)
    params = Parameters(zero, np.full(2, 0.04), zero, zero, zero, zero, zero, zero, zero)
    return graph, params


def _attempt(volume, dt, graph, params, *, rejected):
    stage, updated, verr, herr, ratio, flow, _ = jax.device_get(probe(volume, dt, graph, params, .01, .1))
    return dict(time=100.0, dt=dt, rejected=rejected, stage=stage.copy(), volume=updated, volume_error=verr,
                depth_error=herr, ratio=ratio, time_integral_times_six=(6 * dt) * flow)


def test_same_state_replay_separates_stage_state_and_direct_rate_discrepancies():
    configure_jax()
    graph, params = _river()
    coords = np.array([[2, 3], [2, 4]])
    volume = np.array([50.0, 15.0])
    rejected = _attempt(volume, .5, graph, params, rejected=True)
    retry = _attempt(volume, .1, graph, params, rejected=False)
    altered = rejected["stage"][3]
    altered[0, 0] += 1.0
    altered[1] = river_depth(altered[0], graph)
    altered[2], altered[3] = river_rates(altered[0], params, graph)
    retry["stage"][1, 2, 1] += 0.25

    observation = same_state_replay([rejected, retry], graph, params, coords, epsilon=.01, minimum=.1)
    assert observation["paired_trials"] is False
    assert "from_jax_attempt_start" not in observation
    started = observation["from_attempt_start"]
    staged = observation["at_recorded_stage"]
    assert started["attempts"] == staged["attempts"] == 2
    assert started["rejected_attempts"] == staged["rejected_attempts"] == 1
    assert started["compared_count"] == 114
    assert started["failed_attempts"] == 2
    first = started["first_failure"]
    assert (first["attempt_1based"], first["stage_1based"], first["quantity"]) == (1, 4, "stage_volume")
    assert first["rejected"] is True
    assert first["cell_1based"] == [2, 3]
    assert started["quantities"]["stage_volume"]["max_absolute"]["absolute_difference"] == 1.0
    assert started["quantities"]["updated_volume"]["failed_count"] == 0
    assert started["quantities"]["reported_flow"]["failed_count"] == 0

    assert staged["compared_count"] == 72
    assert staged["failed_count"] == staged["failed_attempts"] == 1
    point = staged["first_failure"]
    assert point == staged["max_failure"] == staged["quantities"]["stage_net_rate"]["max_absolute"]
    assert (point["attempt_1based"], point["time_s"], point["dt_s"], point["stage_1based"]) == (2, 100.0, .1, 2)
    assert point["quantity"] == "stage_net_rate"
    assert point["rejected"] is False
    assert point["cell_1based"] == [2, 4]
    assert np.isclose(point["absolute_difference"], 0.25)
    assert staged["quantities"]["stage_flow"]["failed_count"] == 0


def test_nonfinite_comparison_is_reported_in_the_replay_summary():
    configure_jax()
    graph, params = _river()
    coords = np.array([[2, 3], [2, 4]])
    reference = _attempt(np.array([50.0, 15.0]), .5, graph, params, rejected=False)
    reference["stage"][3, 3, 1] = np.nan

    result = same_state_replay([reference], graph, params, coords, epsilon=.01, minimum=.1)
    for name in ("from_attempt_start", "at_recorded_stage"):
        summary = result[name]
        assert summary["invalid_comparisons"] == summary["failed_attempts"] == 1
        assert summary["failed_count"] == 0
        assert summary["first_failure"] is None
        problem = summary["first_invalid_comparison"]
        assert problem["quantity"] == "stage_flow"
        assert problem["first_fortran_nonfinite_index_0based"] == [3, 1]


def test_paired_replays_change_volume_and_dt_independently():
    configure_jax()
    graph, params = _river()
    coords = np.array([[2, 3], [2, 4]])
    reference_volume = np.array([50.0, 15.0])
    jax_volume = np.array([55.0, 12.0])
    reference = _attempt(reference_volume, .5, graph, params, rejected=False)
    candidate = dict(time=100.0, dt=.1, reject=False, volume=jax_volume)

    result = same_state_replay([reference], graph, params, coords, epsilon=.01, minimum=.1, jax_trials=[candidate])
    assert result["paired_trials"] is True
    assert result["from_attempt_start"]["failed_count"] == 0
    assert result["at_recorded_stage"]["failed_count"] == 0
    for name, volume, dt in (
        ("from_jax_volume", jax_volume, .5),
        ("from_jax_dt", reference_volume, .1),
        ("from_jax_attempt_start", jax_volume, .1),
    ):
        summary = result[name]
        assert summary["compared_count"] == 26
        assert summary["failed_attempts"] == 1
        assert set(summary["quantities"]) == {"stage_net_rate", "stage_flow", "reported_flow"}
        stage, *_, reported, _ = probe(volume, dt, graph, params, .01, .1)
        for quantity, expected in (("stage_net_rate", stage[:, 2]), ("stage_flow", stage[:, 3]),
                                   ("reported_flow", reported)):
            point = summary["quantities"][quantity]["max_absolute"]
            index = tuple(i - 1 for i in point["index_1based"])
            assert point["jax"] == float(expected[index])
            assert point["dt_s"] == dt
            assert point["reference_dt_s"] == .5
