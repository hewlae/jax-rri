"""Exercise the research interface with a generated basin and no external files."""

from dataclasses import replace
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rri.domain import load_case
from rri.execution import solve_small
from rri.research import prepare
from rri.runtime import configure_jax
from rri.solver import Settings
from rri.verification.cases.synthetic import write_coupled_basin


@pytest.fixture(autouse=True)
def cpu_x64():
    configure_jax()


@pytest.fixture
def control(tmp_path):
    return write_coupled_basin(tmp_path)


def test_prepare_rejects_single_precision_without_changing_jax(control):
    program = """
import sys
import jax

assert not jax.config.jax_enable_x64 and jax.config.jax_platforms == "cpu"
from rri.research import prepare

try:
    prepare(sys.argv[1])
except RuntimeError as error:
    assert "JAX_ENABLE_X64" in str(error) and "JAX_PLATFORMS" in str(error)
else:
    raise AssertionError("prepare accepted single precision")
assert not jax.config.jax_enable_x64 and jax.config.jax_platforms == "cpu"
"""
    env = dict(os.environ, JAX_ENABLE_X64="0", JAX_PLATFORMS="cpu")
    subprocess.run([sys.executable, "-c", program, str(control)], env=env, check=True)


def test_restart_matches_continuous_run_with_changed_inputs(control):
    case = load_case(control.parent)
    model = prepare(control, gauges=["downstream", "upstream"], limit=16)
    assert model.gauge_names == ("downstream", "upstream")
    np.testing.assert_array_equal(model.rain_times, case.forcing.times)
    u = model.default_inputs
    rain = u.rain * 1.5
    depth = model.initial_river_depth * 0.8
    trial = u.replace(slope_n=u.slope_n * 1.2, rain=rain, ksv=u.ksv * 1.1)
    start = model.start(river_depth=depth)
    assert start.step == 0
    assert start.storage_reference < model.start().storage_reference
    first = model.run(start, trial, steps=4)
    first.check()
    assert first.end.step == 4
    last = jax.jit(lambda restart: model.run(restart, trial, steps=model.steps - 4))(first.end)
    last.check()
    assert last.end.step == model.steps
    overrun = model.run(last.end, trial, steps=1)
    with pytest.raises(ArithmeticError, match="interval outside forcing horizon"):
        overrun.check()
    assert overrun.end.step == model.steps
    np.testing.assert_array_equal(first.time_seconds, [300, 600, 900, 1200])
    np.testing.assert_array_equal(last.time_seconds, np.arange(5, 25) * model.dt)

    changed = replace(case, initial=case.initial._replace(river=depth),
                      forcing=case.forcing._replace(rain=rain),
                      params=case.params._replace(slope_n=case.params.slope_n * 1.2, ksv=case.params.ksv * 1.1))
    state, obs = solve_small(changed, Settings(case.dt, case.river_dt, limit=16))
    for actual, expected in zip(last.end._core, state, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=5e-12, atol=1e-12)
    for key, expected in (("gauge_depth", obs.stage[:, ::-1]), ("discharge", obs.discharge[:, ::-1])):
        joined = np.concatenate((getattr(first, key), getattr(last, key)))
        np.testing.assert_allclose(joined, expected, rtol=5e-12, atol=1e-12)
    for i, (head, tail) in enumerate(zip(first.balance, last.balance, strict=True)):
        np.testing.assert_allclose(np.concatenate((head, tail)), obs.storage[:, i], rtol=5e-12, atol=1e-12)
    np.testing.assert_array_equal(model.default_inputs.rain, case.forcing.rain)
    np.testing.assert_array_equal(model.default_inputs.ksv, case.params.ksv)
    np.testing.assert_array_equal(model.start().river_depth, case.initial.river)


def test_jitted_objective_and_derivatives(control):
    model = prepare(load_case(control.parent), gauges=["downstream"])
    u = model.default_inputs

    def loss(x, reverse=False, limit=model.settings.limit):
        # Frame zero marks the start time and must not contribute any rainfall.
        rain = (u.rain * x[2]).at[0].set(0.01)
        start = model.start(river_depth=model.initial_river_depth * x[1])
        trial = u.replace(slope_n=u.slope_n * x[0], rain=rain, ksv=u.ksv * x[3])
        configured = model.with_settings(enable_reverse=reverse, limit=limit)
        window = configured.run(start, trial, steps=4)
        assert window.discharge.shape == window.gauge_depth.shape == (4, 1)
        return jnp.mean((window.discharge / 0.1)**2 + (window.gauge_depth / 0.1)**2), window

    x = jnp.array([1.0, 0.8, 1.0, 1.0])
    differentiate = jax.jit(jax.value_and_grad(lambda z: loss(z, True), has_aux=True))
    (value, window), grad = differentiate(x)
    window.check(value, grad)

    # The same objective also fits in a single short block.
    compact = jax.jit(jax.value_and_grad(lambda z: loss(z, True, 16), has_aux=True))
    (small_value, small), small_grad = compact(x)
    small.check(small_value, small_grad)
    np.testing.assert_allclose(small.discharge, window.discharge, rtol=5e-12, atol=1e-12)
    np.testing.assert_allclose(small_value, value, rtol=5e-12)
    np.testing.assert_allclose(small_grad, grad, rtol=1e-9)
    np.testing.assert_array_equal(small.end.max_river_attempts, window.end.max_river_attempts)
    np.testing.assert_array_equal(small.end.max_slope_attempts, window.end.max_slope_attempts)

    # 8 mm/h over 8 cells of 100 m by 100 m for 20 minutes.
    np.testing.assert_allclose(window.balance.rain[-1], 0.008 * 80000 / 3, rtol=1e-12)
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
    model = prepare(control, limit=16)
    u = model.default_inputs
    first = model.run(model.start(), u, steps=1)
    first.check()
    failed = model.with_settings(limit=1).run(first.end, u, steps=2)
    assert not failed.status.ok and failed.end.step == 1
    for series in (failed.discharge, failed.gauge_depth, *failed.balance):
        assert np.isnan(series).all()
    np.testing.assert_array_equal(failed.time_seconds, [-1, -1])
    for actual, expected in zip(failed.end._core, first.end._core, strict=True):
        np.testing.assert_array_equal(actual, expected)
    resumed = model.run(model.new_period(failed.end), u, steps=1)
    for trial in (failed, resumed):
        with pytest.raises(ArithmeticError, match="attempt limit"):
            trial.check(0.0)
    model.run(first.end, u, steps=1).check()


def test_batched_failures_are_local_and_survive_continuation(control):
    model = prepare(control, limit=16)
    u = model.default_inputs

    def member(factor, future):
        # Even a bad rain frame beyond this window invalidates the trial.
        inputs = u.replace(slope_n=u.slope_n * factor, rain=u.rain.at[-1, 0].set(future))
        return model.run(model.start(), inputs, steps=1)

    batch = jax.jit(jax.vmap(member))
    healthy = batch(jnp.array([1., 0.8, 1.2]), jnp.zeros(3))
    healthy.check(healthy.discharge)
    mixed = batch(jnp.array([1., 0., 1.]), jnp.array([0., 0., jnp.nan]))
    np.testing.assert_array_equal(mixed.discharge[0], healthy.discharge[0])
    np.testing.assert_array_equal(mixed.status.ok, [True, False, False])
    np.testing.assert_array_equal(mixed.end.step, [1, 0, 0])
    jax.tree.map(lambda x: x[0], mixed).check()
    with pytest.raises(ArithmeticError, match=r"\[1\].*slope_n.*\[2\].*rain"):
        mixed.check(0.0)
    advanced = jax.vmap(lambda s: model.run(s, u, steps=1))(mixed.end)
    np.testing.assert_array_equal(advanced.status.code, mixed.status.code)
    np.testing.assert_array_equal(advanced.end.step, [2, 0, 0])
    with pytest.raises(ArithmeticError, match="invalid input"):
        advanced.check(0.0)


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
    u = model.default_inputs
    for key in ("slope_n", "ksv", "rain"):
        with pytest.raises(ValueError, match=key):
            u.replace(**{key: [1.0]})
    with pytest.raises(ValueError, match="river_depth"):
        model.start(river_depth=[1.0])
    assert not model.start(river_depth=-model.initial_river_depth).status.ok
    start = model.start()
    for steps in (-1, 0, 25, 1.5, True):
        with pytest.raises(ValueError, match="steps"):
            model.run(start, u, steps=steps)
    other = prepare(case)
    with pytest.raises(ValueError):
        other.run(start, other.default_inputs, steps=1)
    for bad in (0, -1, np.nan, np.inf):
        assert not model.run(start, u.replace(slope_n=u.slope_n * bad), steps=1).status.ok
    assert not model.run(start, u.replace(rain=-u.rain), steps=1).status.ok
    invalid_time = model.run(replace(start, step=jnp.int32(-1)), u, steps=1)
    with pytest.raises(ArithmeticError, match="interval outside forcing horizon"):
        invalid_time.check()


def test_preparation_is_independent_of_later_case_edits(control):
    case = load_case(control.parent)
    model = prepare(case, gauges="upstream")
    assert model.gauge_names == ("upstream",)
    case.initial.river[:] = 0
    case.forcing.rain[:] = 0
    case.steps = 1
    assert model.initial_river_depth.max() > 0 and model.default_inputs.rain.max() > 0
    assert model.steps == 24


def test_control_file_can_reference_shared_rain(tmp_path):
    control = write_coupled_basin(tmp_path / "case")
    (control.parent / "rain.txt").rename(tmp_path / "rain.txt")
    control.write_text(control.read_text().replace("rain.txt", "../rain.txt"))
    model = prepare(control, gauges="downstream")
    assert model.default_inputs.rain.max() > 0
    assert isinstance(model.start().slope_depth, jax.Array)


def test_initial_depth_sensitivity_crosses_window_boundary(control):
    model = prepare(control, gauges="downstream", limit=16)
    u = model.default_inputs

    def forecast(scale, *, split):
        start = model.start(river_depth=model.initial_river_depth * scale)
        if split:
            def advance(state, _):
                window = model.run(state, u, steps=4)
                return window.end, (window.gauge_depth[-1, 0], window.status)

            end, (depths, status) = jax.lax.scan(advance, start, None, length=2)
            return depths[-1], (end, status)
        result = model.run(start, u, steps=8)
        return result.gauge_depth[-1, 0], (result.end, result.status)

    value, tangent, full = jax.jvp(lambda x: forecast(x, split=False), (1.,), (1.,), has_aux=True)
    full[1].check(value, tangent)
    assert abs(tangent) > 1e-9
    output, derivative, tail = jax.jvp(lambda x: forecast(x, split=True), (1.,), (1.,), has_aux=True)
    tail[1].check(output, derivative)
    assert tail[0].step == full[0].step == 8
    np.testing.assert_allclose(tail[0].river_depth, full[0].river_depth, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose([output, derivative], [value, tangent], rtol=1e-9, atol=1e-12)
