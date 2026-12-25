"""Compare JAX execution paths using synthetic inputs, independently of Fortran."""

from dataclasses import replace
import json
import subprocess
import sys

import numpy as np
import pytest

from rri.checkpoint import load_checkpoint
from rri.domain import load_case
from rri.execution import check_state, solve_small
from rri.runtime import configure_jax
from rri.solver import Observation, Settings, initial_state, snapshot_step, trajectory
from rri.verification.simulation.recording import simulate_case
from rri.verification.cases.synthetic import write_coupled_basin


STORAGE_FIELDS = ("rain", "out", "storage", "balance", "slope", "river", "infiltration")
SIGNATURE = "synthetic-coupled-basin"


@pytest.fixture
def basin(tmp_path):
    configure_jax()
    control = write_coupled_basin(tmp_path / "input")
    case = load_case(control.parent)
    return control, case, Settings(case.dt, case.river_dt)


def _run_cli(control):
    return subprocess.run(
        [sys.executable, "-m", "rri", "run", str(control)],
        cwd=control.parent, capture_output=True, text=True, timeout=60, check=False,
    )


def _record(case, settings, run, *, resume=None):
    run.mkdir()
    return simulate_case(case, settings, run, SIGNATURE, resume=resume)


def _read_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def _assert_binary64_close(actual, expected):
    # These paths integrate the same discrete equations. Allow float64
    # roundoff from compilation and chunk boundaries, not model error.
    np.testing.assert_allclose(actual, expected, rtol=5e-12, atol=1e-12, equal_nan=False)


def _assert_fixed_text(actual, expected):
    # The CLI prints five decimal places for depths and discharges.
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0.5e-5 + 1e-12, equal_nan=False)


def _assert_storage_text(path, expected):
    # Each Ew.7 token is rounded to half a unit of its last mantissa digit.
    tokens = np.loadtxt(path, dtype=str, ndmin=2)
    values = tokens.astype(float)
    assert values.shape == expected.shape
    exponents = np.array([int(token.split("E")[1]) for token in tokens.flat]).reshape(tokens.shape)
    half_quantum = 0.5 * 10.0 ** (exponents - 7)
    np.testing.assert_array_less(np.abs(values - expected), half_quantum + 1e-12)


def test_cli_adjoint_and_recording_match_on_the_coupled_basin(basin, tmp_path):
    control, case, settings = basin
    work = control.parent
    cli = _run_cli(control)
    assert cli.returncode == 0, cli.stdout + cli.stderr

    run = tmp_path / "verification"
    summary = _record(case, settings, run)
    assert summary["nonnegative_and_finite"]
    series = _read_npz(run / "series.npz")

    # Force multiple rematerialization blocks and a tail in the adjoint path.
    adjoint = replace(settings, adjoint=True, checkpoint_steps=5)
    state, observed = solve_small(case, adjoint)
    check_state(state)
    assert (summary["cells"], summary["river_cells"]) == (8, 4)
    assert case.steps == 24
    np.testing.assert_array_equal(case.snapshots * case.dt, [1800, 3600, 5400, 7200])
    np.testing.assert_array_equal(series["time_seconds"], [3600, 7200])
    np.testing.assert_array_equal(series["gauge_names"], ["upstream", "downstream"])
    np.testing.assert_array_equal(series["storage_fields"], STORAGE_FIELDS)
    hourly = series["time_seconds"] // case.dt - 1
    for filename, key in (("hydro.txt", "discharge"), ("hydro_hr.txt", "stage")):
        text = np.loadtxt(work / filename, ndmin=2)
        np.testing.assert_array_equal(text[:, 0], series["time_seconds"])
        _assert_binary64_close(series[key], getattr(observed, key)[hourly])
        _assert_fixed_text(text[:, 1:], series[key])
        assert (text[:, 1:] > 0).all()

    initial = initial_state(case.graph, case.initial)
    initial_volumes = [730.0, 172.5, 140.0]  # Surface, river and soil, independently in m³.
    np.testing.assert_allclose(initial.initial_storage, sum(initial_volumes), rtol=0, atol=1e-12)
    storage = series["storage"]
    _assert_binary64_close(storage, observed.storage)
    initial_row = [0, 0, sum(initial_volumes), 0, *initial_volumes]
    expected_text = np.zeros((case.steps + 1, 10))
    expected_text[:, [0, 3, 4, 5, 6, 7, 8]] = np.vstack((initial_row, storage))
    _assert_storage_text(work / "out/storage.dat", expected_text)

    # Eight 100 m square cells receive 8 mm/h for 0.5 h and 2 mm/h for 0.5 h.
    seconds = np.arange(1, 25) * 300
    rain_depth_mm = (8 * np.minimum(seconds, 1800) + 2 * np.clip(seconds - 1800, 0, 1800)) / 3600
    rain, out, total, balance, slope, river, soil = storage.T
    # 1e-9 m³ allows accumulated binary64 rounding over 24 steps and
    # O(1000 m³) storage, while bounding mass drift in this synthetic case.
    np.testing.assert_allclose(rain, rain_depth_mm * 80, rtol=0, atol=1e-9)
    np.testing.assert_allclose(total, slope + river + soil, rtol=0, atol=1e-9)
    np.testing.assert_allclose(balance, rain - out - total + sum(initial_volumes), rtol=0, atol=1e-9)
    np.testing.assert_allclose(balance, 0, rtol=0, atol=1e-9)
    assert out[-1] > 0
    assert soil[-1] > initial_volumes[2]

    active = case.slope_index >= 0
    river_cells = np.flatnonzero(active)[case.graph.river_cell]
    end, saved_state, _ = load_checkpoint(run / "checkpoint-000024.npz", initial, SIGNATURE)
    assert end == case.steps
    for field in state._fields:
        _assert_binary64_close(getattr(saved_state, field), getattr(state, field))
    snapshot_state = initial
    next_step = 0
    args = (case.graph, case.params, case.forcing, case.gauge_river, adjoint)
    for index, step in enumerate(case.snapshots, 1):
        snapshot_state, _ = trajectory(snapshot_state, np.arange(next_step, step - 1, dtype=np.int32), *args)
        snapshot_state, _, snapshot_flow = snapshot_step(snapshot_state, np.int32(step - 1), *args)
        check_state(snapshot_state)
        next_step = step
        snapshot = _read_npz(run / f"snapshot-{index:06d}.npz")
        assert snapshot["step"].item() == step
        for field in ("hs", "hr", "qr"):
            text = np.loadtxt(work / "out" / f"{field}_{index:06d}.out", ndmin=2)
            _assert_fixed_text(text, snapshot[field])
            assert np.any(text > 0), field
        # Gauges index the same interval-mean reach flow and end-of-step depth.
        gauges = river_cells[case.gauge_river]
        _assert_binary64_close(snapshot["qr"].flat[gauges], observed.discharge[step - 1])
        _assert_binary64_close(snapshot["hr"].flat[gauges], observed.stage[step - 1])
        _, saved, _ = load_checkpoint(run / f"checkpoint-{step:06d}.npz", initial, SIGNATURE)
        _assert_binary64_close(snapshot["hs"][active], saved.hs)
        _assert_binary64_close(snapshot["hr"].flat[river_cells], saved.hr)
        _assert_binary64_close(snapshot["hs"][active], snapshot_state.hs)
        _assert_binary64_close(snapshot["hr"].flat[river_cells], snapshot_state.hr)
        _assert_binary64_close(snapshot["qr"].flat[river_cells], snapshot_flow)
        ff = np.loadtxt(work / "out" / f"gampt_ff_{index:06d}.out", ndmin=2)
        _assert_fixed_text(ff[active], saved.infiltrated)
        _assert_binary64_close(
            [np.sum(saved.hs) * case.graph.area,
             np.dot(saved.hr, case.graph.river_area),
             np.sum(saved.infiltrated) * case.graph.area],
            storage[step - 1, 4:],
        )


def test_split_and_resumed_execution_preserve_state_and_history(basin, tmp_path):
    _, case, settings = basin
    initial = initial_state(case.graph, case.initial)
    steps = np.arange(case.steps, dtype=np.int32)
    args = (case.graph, case.params, case.forcing, case.gauge_river, settings)
    end, whole = trajectory(initial, steps, *args)
    split = 7  # An external step that is neither a snapshot nor a gauge time.
    middle, first = trajectory(initial, steps[:split], *args)
    check_state(middle)
    split_end, tail = trajectory(middle, steps[split:], *args)
    check_state(split_end)
    for actual, expected in zip(split_end, end, strict=True):
        _assert_binary64_close(actual, expected)
    for prefix, suffix, expected in zip(first, tail, whole, strict=True):
        _assert_binary64_close(np.concatenate((prefix, suffix)), expected)

    continuous = tmp_path / "continuous"
    summary = _record(case, settings, continuous)
    # A completed hourly row, storage prefix and two snapshots must survive restart.
    resume_step = int(case.snapshots[1])
    checkpoint = continuous / f"checkpoint-{resume_step:06d}.npz"
    step, restored, history = load_checkpoint(checkpoint, initial, SIGNATURE)
    assert step == resume_step == 12
    assert all(np.any(value > 0) for value in (restored.hs, restored.hr, restored.infiltrated))
    hour = slice(resume_step - 1, resume_step)
    expected = Observation(whole.discharge[hour], whole.stage[hour], whole.storage[:resume_step])
    for actual, values in zip(history, expected, strict=True):
        _assert_binary64_close(actual, values)

    resumed = tmp_path / "resumed"
    assert _record(case, settings, resumed, resume=checkpoint) == summary
    artifacts = ("series.npz", "checkpoint-000024.npz",
                 *(f"snapshot-{index:06d}.npz" for index in range(1, 5)))
    for name in artifacts:
        original = _read_npz(continuous / name)
        repeated = _read_npz(resumed / name)
        assert repeated.keys() == original.keys()
        for field in original:
            np.testing.assert_array_equal(repeated[field], original[field], err_msg=f"{name}: {field}")


def test_accuracy_failure_records_only_the_completed_prefix(basin, tmp_path):
    _, case, settings = basin
    # A dry channel completes step 1, then receives water from the wet slopes.
    case = replace(case, initial=case.initial._replace(river=np.zeros_like(case.initial.river)))
    settings = replace(settings, river_flux_atol=1e-21, river_flux_rtol=0.0)
    initial = initial_state(case.graph, case.initial)
    args = (case.graph, case.params, case.forcing, case.gauge_river)
    first, prefix = trajectory(initial, np.array([0], dtype=np.int32), *args, settings)
    check_state(first)
    assert np.any(first.hr > 0)
    for config in (settings, replace(settings, adjoint=True)):
        failed, observed = solve_small(case, config)
        assert failed.step_limit_hit
        assert int(failed.river_accuracy_step) == 2
        with pytest.raises(ArithmeticError, match=r"River accuracy.*external step 2"):
            check_state(failed)
        for field, value in zip(observed, prefix, strict=True):
            _assert_binary64_close(field[:1], value)
            assert np.isnan(field[1:]).all()
        for name in ("hs", "hr", "infiltrated", "rain", "out"):
            np.testing.assert_array_equal(getattr(failed, name), getattr(first, name))

    run = tmp_path / "failed-verification"
    with pytest.raises(ArithmeticError, match=r"River accuracy.*external step 2"):
        _record(case, settings, run)
    diagnostic = json.loads((run / "failure.json").read_text())
    assert diagnostic["reason"] == "river_accuracy_at_minimum_step"
    assert diagnostic["external_step"] == 2
    assert diagnostic["last_completed_step"] == 1
    assert diagnostic["interval_start_s"] == case.dt
    assert 0 < diagnostic["attempted_dt_s"] <= 0.1
    assert diagnostic["flux_error_ratio"] > 1
    checkpoint = run / diagnostic["last_completed_checkpoint"]
    step, restored, history = load_checkpoint(checkpoint, initial, SIGNATURE)
    assert step == 1
    check_state(restored)
    for actual, expected in zip(restored, first, strict=True):
        np.testing.assert_array_equal(actual, expected)
    _assert_binary64_close(history.storage, prefix.storage)
    assert history.stage.shape == history.discharge.shape == (0, len(case.gauge_names))
    assert {path.name for path in run.iterdir()} == {"failure.json", "checkpoint-000001.npz"}


def test_cli_reports_failure_even_when_partial_rri_outputs_exist(basin):
    control, _, _ = basin
    work = control.parent
    rain = work / "rain.txt"
    valid_prefix, _, _ = rain.read_text().partition("7200 1 1\n")
    # A finite input rate chosen to overflow the hydraulic calculation after
    # the first hour. The CLI must preserve the completed prefix and fail.
    rain.write_text(valid_prefix + "7200 1 1\n1e300\n")

    cli = _run_cli(control)
    assert cli.returncode == 1, cli.stdout + cli.stderr
    assert "JAX produced nonfinite state" in cli.stderr
    assert sorted(path.name for path in (work / "out").glob("hs_*.out")) == [
        "hs_000001.out", "hs_000002.out",
    ]
    hydro = np.loadtxt(work / "hydro.txt", ndmin=2)
    np.testing.assert_array_equal(hydro[:, 0], [3600])
    assert np.isfinite(hydro).all()
    # The rejected batch contributes no rows to storage.dat.
    storage = np.loadtxt(work / "out/storage.dat", ndmin=2)
    assert storage.shape == (13, 10)
    assert np.isfinite(storage).all()
