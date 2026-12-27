"""Exercise the research interface with a generated basin and no external files."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rri.domain import load_case
from rri.execution import solve_small
from rri.research import prepare
from rri.solver import Settings
from rri.verification.cases.synthetic import write_coupled_basin


@pytest.fixture
def control(tmp_path):
    return write_coupled_basin(tmp_path)


def test_restart_matches_continuous_run_with_changed_inputs(control):
    case = load_case(control.parent)
    model = prepare(control, gauges=["downstream", "upstream"], limit=16)
    assert model.gauge_names == ("downstream", "upstream")
    np.testing.assert_array_equal(model.rain_times, case.forcing.times)
    rain = model.rain * 1.5
    depth = model.river_depth * 0.8
    start = model.start(slope_factor=1.2, rain=rain, river_depth=depth)
    assert start.next_step == 0
    assert start.state.initial_storage < model.start().state.initial_storage
    first = model.run(start, 4)
    first.check()
    assert first.end.next_step == 4
    last = jax.jit(lambda restart: model.run(restart, model.steps))(first.end)
    last.check()
    assert last.end.next_step == model.steps
    np.testing.assert_array_equal(first.time_seconds, [300, 600, 900, 1200])
    np.testing.assert_array_equal(last.time_seconds, np.arange(5, 25) * model.dt)

    changed = replace(case, initial=case.initial._replace(river=depth),
                      forcing=case.forcing._replace(rain=rain),
                      params=case.params._replace(slope_n=case.params.slope_n * 1.2))
    state, obs = solve_small(changed, Settings(case.dt, case.river_dt, limit=16))
    for actual, expected in zip(last.end.state, state, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=5e-12, atol=1e-12)
    for key, expected in (("stage", obs.stage[:, ::-1]), ("discharge", obs.discharge[:, ::-1]),
                          ("storage", obs.storage)):
        joined = np.concatenate((getattr(first, key), getattr(last, key)))
        np.testing.assert_allclose(joined, expected, rtol=5e-12, atol=1e-12)
    np.testing.assert_array_equal(model.start().rain, case.forcing.rain)
    np.testing.assert_array_equal(model.start().state.hr, case.initial.river)


def test_jitted_objective_and_derivatives(control):
    model = prepare(load_case(control.parent), gauges=["downstream"], limit=16)

    def loss(x, adjoint=False):
        # Frame zero marks the start time and must not contribute any rainfall.
        rain = (model.rain * x[2]).at[0].set(0.01)
        start = model.start(slope_factor=x[0], river_depth=model.river_depth * x[1], rain=rain)
        window = model.run(start, 4, adjoint=adjoint)
        assert window.discharge.shape == window.stage.shape == (4, 1)
        return jnp.mean((window.discharge / 0.1)**2 + (window.stage / 0.1)**2), window

    x = jnp.array([1.0, 0.8, 1.0])
    differentiate = jax.jit(jax.value_and_grad(lambda z: loss(z, True), has_aux=True))
    (value, window), grad = differentiate(x)
    window.check(value, grad)
    # 8 mm/h over 8 cells of 100 m by 100 m for 20 minutes.
    np.testing.assert_allclose(window.end.state.rain, 0.008 * 80000 / 3, rtol=1e-12)
    assert (np.abs(grad) > 1e-6).all()
    for direction, derivative in zip(jnp.eye(len(x)), grad, strict=True):
        primal, tangent, normal = jax.jvp(loss, (x,), (direction,), has_aux=True)
        normal.check(primal, tangent)
        np.testing.assert_allclose(primal, value, rtol=5e-12)
        np.testing.assert_allclose(tangent, derivative, rtol=1e-9)
        plus, high = loss(x + direction * 1e-5)
        minus, low = loss(x - direction * 1e-5)
        high.check(plus)
        low.check(minus)
        np.testing.assert_allclose((plus - minus) / 2e-5, derivative, rtol=1e-6)
    with pytest.raises(ArithmeticError, match="Nonfinite"):
        window.check(value, {"gradient": np.nan})


def test_failed_runs_are_invalid_even_with_finite_loss(control):
    model = prepare(control, limit=1)
    failed = model.run(model.start(), 1)
    assert not failed.end.ok
    assert np.isnan(failed.discharge).all() and np.isnan(failed.stage).all()
    with pytest.raises(ArithmeticError, match="exhausted"):
        failed.check(0.0)

    model = prepare(control, limit=16)
    # Even a bad frame outside this window must invalidate the trial.
    rain = model.rain.at[-1, 0].set(jnp.nan)
    invalid = model.run(model.start(rain=rain), 1)
    assert not invalid.end.ok
    assert not model.run(invalid.end, 2).end.ok
    with pytest.raises(ArithmeticError, match="Invalid"):
        invalid.check(0.0)


def test_reject_invalid_gauges_inputs_and_windows(control):
    case = load_case(control.parent)
    for names in ([], ["missing"], ["upstream", "upstream"]):
        with pytest.raises(ValueError, match="gauge"):
            prepare(case, gauges=names)
    with pytest.raises(ValueError, match="ambiguous"):
        prepare(replace(case, gauge_names=("a", "a")), gauges=["a"])
    for index in (-1, 3, 4):
        with pytest.raises(ValueError, match="interior"):
            prepare(replace(case, gauge_river=np.array([index, 2])))
    with pytest.raises(ValueError, match="limit"):
        prepare(case, limit=0)
    model = prepare(case)
    for key in ("slope_factor", "river_depth", "rain"):
        with pytest.raises(ValueError, match=key):
            model.start(**{key: [1.0]})
    assert not model.start(slope_factor=0).ok
    assert not model.start(river_depth=-model.river_depth).ok
    assert not model.start(rain=-model.rain).ok
    start = model.start()
    for stop in (-1, 0, 25, 1.5, True):
        with pytest.raises(ValueError, match="steps"):
            model.run(start, stop)
    with pytest.raises(ValueError, match="different"):
        prepare(case).run(start, 1)


def test_preparation_is_independent_of_later_case_edits(control):
    case = load_case(control.parent)
    model = prepare(case, gauges="upstream")
    assert model.gauge_names == ("upstream",)
    case.initial.river[:] = 0
    case.forcing.rain[:] = 0
    case.steps = 1
    assert model.river_depth.max() > 0 and model.rain.max() > 0
    assert model.steps == 24


def test_control_file_can_reference_shared_rain(tmp_path):
    control = write_coupled_basin(tmp_path / "case")
    (control.parent / "rain.txt").rename(tmp_path / "rain.txt")
    control.write_text(control.read_text().replace("rain.txt", "../rain.txt"))
    model = prepare(control, gauges="downstream")
    assert model.rain.max() > 0
    assert isinstance(model.start().state.hs, jax.Array)


def test_initial_depth_sensitivity_crosses_window_boundary(control):
    model = prepare(control, gauges="downstream", limit=16)

    def forecast(scale, *, split):
        start = model.start(river_depth=model.river_depth * scale)
        if split:
            start = model.run(start, 4).end
        result = model.run(start, 8)
        return result.stage[-1, 0], result

    value, tangent, full = jax.jvp(lambda x: forecast(x, split=False), (1.,), (1.,), has_aux=True)
    full.check(value, tangent)
    assert abs(tangent) > 1e-9
    output, derivative, tail = jax.jvp(lambda x: forecast(x, split=True), (1.,), (1.,), has_aux=True)
    tail.check(output, derivative)
    np.testing.assert_allclose([output, derivative], [value, tangent], rtol=1e-9, atol=1e-12)
