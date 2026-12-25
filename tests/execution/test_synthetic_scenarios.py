"""Fixed synthetic scenarios exercise verification without any external assets."""

from dataclasses import replace
from functools import partial
import json
import shutil
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rri import __main__ as direct_cli
from rri.casefiles import write_json
from rri.domain import load_case
from rri.execution import check_state, solve_small
from rri.runtime import configure_jax
from rri.solver import (
    STORAGE_FIELDS, Settings, crest_exchange, initial_state, integrate, river_depth, river_rates,
    river_area_ratio, river_storage_area, river_volume, slope_rates, snapshot_step,
)
from rri.verification import __main__ as verify_cli
from rri.verification.simulation.comparison import compare_saved
from rri.verification.cases.official import prepare
from rri.verification.cases.synthetic import (
    SYNTHETIC_BASINS, SYNTHETIC_CASE, write_synthetic_basin,
)


NEW_CASES = tuple(name for name in SYNTHETIC_BASINS if name != SYNTHETIC_CASE)


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=5e-12, atol=1e-12, equal_nan=False)


def _scenario_runs(tmp_path, monkeypatch, name):
    monkeypatch.setenv("RRI_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("RRI_UPSTREAM_ROOT", str(tmp_path / "missing-upstream"))
    prepared = prepare(tmp_path, name)
    manifest = json.loads((prepared / "manifest.json").read_text())
    assert manifest["source"] == "rri.verification.cases.synthetic.write_synthetic_basin"
    case = load_case(prepared / "input")

    monkeypatch.setattr(sys, "argv", ["rri-verify", "jax", name])
    verify_cli.main()
    jax_run, = (tmp_path / "jax" / name / manifest["case_id"]).glob("run-*")

    # A normal CLI run provides reference-format artifacts to exercise the
    # comparison entry point. Original-model parity is measured separately.
    reference = tmp_path / "rri-text"
    work = reference / "work"
    shutil.copytree(prepared / "input", work)
    monkeypatch.setattr(sys, "argv", ["rri", "run", str(work / "RRI_Input.txt")])
    direct_cli.main()
    write_json(reference / "run.json", {
        "case": manifest, "status": "success", "build": {"compiler": "JAX normal CLI test double"},
        "settings": {
            "slope_dt_seconds": case.dt, "initial_river_dt_seconds": case.river_dt,
            "steps": case.steps, "snapshot_steps": case.snapshots.tolist(),
        },
    })
    return case, jax_run, reference


@pytest.mark.parametrize("name", NEW_CASES)
def test_scenario_through_normal_adjoint_and_recorded_runs(tmp_path, monkeypatch, name):
    case, jax_run, reference = _scenario_runs(tmp_path, monkeypatch, name)
    report = json.loads(compare_saved(tmp_path, jax_run, reference, check=True).read_text())
    assert report["comparison_scope"]["gauge_cells_1_based"] == list(
        map(list, SYNTHETIC_BASINS[name].gauge_cells)
    )
    assert {key: metric["count"] for key, metric in report["snapshots"].items()} == {
        "hs": 32, "hr_river": 12, "qr_river": 12,
    }
    assert report["hydro"]["count"] == report["hydro_stage"]["count"] == 4
    dry = name == "synthetic-still-dry"
    assert report["expected_budget_m3"]["cumulative_rain"][-1] == (0.0 if dry else 400.0)
    if dry:
        assert all(report["thresholds"][f"{name}_dry_peak_abs"]["observed"] == 0 for name in (
            "slope_depth_m", "interior_river_depth_m", "interior_river_discharge_m3_s",
            "gauge_stage_m", "gauge_discharge_m3_s",
        ))
    else:
        assert report["hydro"]["actual_peak_abs"] > 5e-6
    if name == "synthetic-no-infiltration":
        assert report["storage"]["infiltration"]["actual_peak_abs"] == 0
    elif not dry:
        assert report["storage"]["infiltration"]["actual_peak_abs"] > 0

    settings = Settings(case.dt, case.river_dt, adjoint=True, checkpoint_steps=5)
    final, observed = solve_small(case, settings)
    check_state(final)
    with np.load(jax_run / "series.npz", allow_pickle=False) as recorded:
        hourly = recorded["time_seconds"] // case.dt - 1
        _close(observed.discharge[hourly], recorded["discharge"])
        _close(observed.stage[hourly], recorded["stage"])
        _close(observed.storage, recorded["storage"])

    state = initial_state(case.graph, case.initial)
    args = case.graph, case.params, case.forcing, case.gauge_river, settings
    index_by_step = {step: index for index, step in enumerate(case.snapshots, start=1)}
    cells = case.graph.river_cell
    for step in range(1, case.steps + 1):
        state, _, q = snapshot_step(state, np.int32(step - 1), *args)
        if step in index_by_step:
            with np.load(jax_run / f"snapshot-{index_by_step[step]:06d}.npz", allow_pickle=False) as recorded:
                _close(state.hs, recorded["hs"].ravel())
                _close(state.hr, recorded["hr"].ravel()[cells])
                _close(q, recorded["qr"].ravel()[cells])
    check_state(state)
    for split, unsplit in zip(state, final, strict=True):
        _close(split, unsplit)


@pytest.mark.parametrize("name, volumes", [
    ("synthetic-still-dry", {
        "out": (3, "0.1000000E-09"),
        "slope": (6, "0.1000000E+01"),
        "river": (7, "0.2000000E+01"),
        "infiltration": (8, "0.3000000E+01"),
    }),
    ("synthetic-no-infiltration", {"infiltration": (8, "0.1000000E+01")}),
])
def test_compare_rejects_identical_nonzero_volumes(tmp_path, monkeypatch, name, volumes):
    _, jax_run, reference = _scenario_runs(tmp_path, monkeypatch, name)
    series_path = jax_run / "series.npz"
    storage_path = reference / "work/out/storage.dat"
    with np.load(series_path, allow_pickle=False) as source:
        series = dict(source)
    tokens = np.loadtxt(storage_path, dtype=str)
    for label, (column, token) in volumes.items():
        series["storage"][-1, STORAGE_FIELDS.index(label)] = float(token)
        tokens[-1, column] = token
    np.savez(series_path, **series)
    np.savetxt(storage_path, tokens, fmt="%s")

    with pytest.raises(ArithmeticError, match="jax_.*_zero_max_abs_m3"):
        compare_saved(tmp_path, jax_run, reference, check=True)
    report_path, = (tmp_path / "verification").glob("*/comparison.json")
    report = json.loads(report_path.read_text())
    for label, (_, token) in volumes.items():
        assert report["storage"][label]["max_abs"] <= 1e-12
        assert report["thresholds"][f"{label}_max_rounding_ratio"]["passed"]
        for model in ("jax", "fortran"):
            assert report["thresholds"][f"{model}_{label}_zero_max_abs_m3"] == {
                "limit": 0.0, "observed": float(token), "passed": False,
            }
    assert report["thresholds"]["jax_reconstructed_balance_max_abs_m3"]["passed"]
    assert report["thresholds"]["fortran_reconstructed_balance_max_rounding_ratio"]["passed"]


def _scenario(tmp_path, name):
    configure_jax()
    write_synthetic_basin(tmp_path, SYNTHETIC_BASINS[name])
    return load_case(tmp_path)


def test_confluence_receives_flow_from_two_reaches(tmp_path):
    case = _scenario(tmp_path, "synthetic-confluence")
    graph = case.graph
    junction = case.gauge_river[1]
    incoming = graph.river.source[graph.river.target == junction]
    assert len(incoming) == 2
    state = initial_state(graph, case.initial)
    _, _, q = snapshot_step(state, jnp.int32(0), graph, case.params, case.forcing,
                            case.gauge_river, Settings(case.dt, case.river_dt))
    assert (q[incoming] > 0).all() and q[junction] > 0


def test_diffusive_slope_carries_flow_on_an_edge_absent_from_d8(tmp_path):
    case = _scenario(tmp_path, "synthetic-diffusion")
    graph, params = jax.tree.map(jnp.asarray, (case.graph, case.params))
    _, flux = slope_rates(jnp.asarray(case.initial.slope), params, graph, return_flow=True)
    # The northwestern cell drains south in D8. Diffusion also connects it east.
    east = (graph.slope.source == 0) & (graph.slope.target == 1)
    assert np.count_nonzero(east) == 1
    assert not graph.slope.kinematic[east].any()
    assert float(flux[east][0]) > 0


def test_dry_start_wets_and_eventually_routes_river_water(tmp_path):
    case = _scenario(tmp_path, "synthetic-dry-start")
    initial = initial_state(case.graph, case.initial)
    final, observed = solve_small(case, Settings(case.dt, case.river_dt))
    assert initial.initial_storage == 0
    assert observed.storage[0, 4] > 0  # First slope storage.
    np.testing.assert_array_equal(observed.discharge[0], 0)
    assert np.max(observed.discharge[1:]) > 0
    assert final.out > 0


def test_first_levee_step_contains_blocked_and_overflowing_reaches(tmp_path):
    case = _scenario(tmp_path, "synthetic-levee")
    settings = Settings(case.dt, case.river_dt)
    graph, params, depths = jax.tree.map(jnp.asarray, (case.graph, case.params, case.initial))
    volume = river_volume(depths.river, graph)
    routed, *_ = integrate(
        volume, jnp.zeros_like(volume), lambda _: (partial(river_rates, params=params, graph=graph), 0.0),
        river_storage_area(graph), 0.0, case.river_dt, 0.1, settings, river=True,
    )
    first_rain = jnp.asarray(case.forcing.rain[1])
    surface, *_ = integrate(
        depths.slope, 0.0, lambda _: (lambda hs: (slope_rates(hs, params, graph) + first_rain, 0.0), 0.0),
        1.0, 0.0, case.dt, 1.0, settings,
    )
    transfer, blocked = crest_exchange(
        surface[graph.river_cell], river_depth(routed, graph), graph.bank_depth, graph.levee,
        river_area_ratio(graph), 2 * case.dt * graph.reach_length / graph.area, with_blocked=True,
    )
    interior = ~graph.river_outlet
    assert np.any(blocked & interior)
    assert np.all(transfer[blocked] == 0)
    assert np.any((transfer < 0) & interior)


def test_first_river_step_rejects_and_retries_at_a_smaller_dt(tmp_path):
    case = _scenario(tmp_path, "synthetic-retry")
    state, _, _, trace, attempts = snapshot_step(
        initial_state(case.graph, case.initial), jnp.int32(0),
        case.graph, case.params, case.forcing, case.gauge_river,
        Settings(case.dt, case.river_dt), trace_reach=0,
    )
    check_state(state)
    assert attempts > 1
    assert trace[0, 2] == 1 and trace[0, 1] == case.river_dt
    assert trace[1, 2] == 0 and 0 < trace[1, 1] < trace[0, 1]
    _close(trace[:int(attempts), 1][trace[:int(attempts), 2] == 0].sum(), case.dt)


@pytest.mark.parametrize("changes, message", [
    ({"direction": ((1, 16, 4, 4), (1, 1, 1, 0))}, "cycles"),
    ({"direction": ((16, 4, 4, 4), (1, 1, 1, 0))}, "leaves the grid"),
    ({"gauge_cells": ((2, 4), (2, 3))}, "interior river gauges"),
    ({"rain_mmh": (0, -1, 0)}, "nonnegative interval rates"),
    ({"river_dt_s": 0}, "routing or infiltration"),
])
def test_invalid_synthetic_definitions_fail_before_writing(tmp_path, changes, message):
    destination = tmp_path / "input"
    with pytest.raises(ValueError, match=message):
        write_synthetic_basin(destination, replace(SYNTHETIC_BASINS[SYNTHETIC_CASE], **changes))
    assert not destination.exists()
