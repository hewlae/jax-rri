"""Numerical contracts for warm starts and river updates on a synthetic basin."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rri.research import prepare
from rri.runtime import configure_jax
from rri.verification.cases.synthetic import write_coupled_basin


@pytest.fixture
def model(tmp_path):
    configure_jax()
    return prepare(write_coupled_basin(tmp_path), gauges="downstream", limit=16)


def test_attempt_maxima_count_rejected_trials_and_survive_failed_intervals(model):
    # A dry river needs one trial. Lower slope roughness forces a rejection
    # of the full 300 s step and two shorter accepted steps.
    model = model.with_settings(river_dt=model.dt)
    start = model.start(river_depth=jnp.zeros_like(model.initial_river_depth))
    assert start.max_river_attempts == start.max_slope_attempts == 0
    u = model.default_inputs
    fast = u.replace(slope_n=u.slope_n * 0.04)
    pilot = model.run(start, fast, steps=1)
    pilot.check()
    assert (pilot.end.max_river_attempts, pilot.end.max_slope_attempts) == (1, 3)

    budget = int(pilot.end.max_slope_attempts)
    replay = model.with_settings(enable_reverse=True, limit=budget).run(start, fast, steps=1)
    replay.check()
    assert (replay.end.max_river_attempts, replay.end.max_slope_attempts) == (1, 3)
    failed = model.with_settings(limit=budget - 1).run(start, fast, steps=1)
    with pytest.raises(ArithmeticError, match="attempt limit"):
        failed.check()
    assert failed.end.max_river_attempts == failed.end.max_slope_attempts == 0


def test_new_period_keeps_absolute_rain_clock_and_physical_state(model):
    factors = jnp.linspace(0.9, 1.2, len(model.slope_cells))
    u = model.default_inputs
    doubled = u.replace(slope_n=u.slope_n * factors, rain=u.rain * 2)
    warm_model = model.with_settings(river_dt=25)
    warm = warm_model.run(model.start(), doubled, steps=5)
    warm.check()
    end = warm.end
    fresh = model.new_period(end)
    assert fresh.step == 5 and warm_model.settings.river_dt == 25
    # Each 300 s outer step takes twelve 25 s river trials and one slope trial.
    assert (end.max_river_attempts, end.max_slope_attempts) == (12, 1)
    assert fresh.max_river_attempts == fresh.max_slope_attempts == 0
    for key in ("slope_depth", "river_depth", "infiltrated"):
        np.testing.assert_array_equal(getattr(fresh, key), getattr(end, key))
    np.testing.assert_array_equal(fresh._core.max_hs, end.slope_depth)
    assert fresh._core.rain == fresh._core.out == 0
    np.testing.assert_allclose(fresh.storage_reference, warm.balance.storage[-1])
    tail = warm_model.run(fresh, doubled, steps=2)
    tail.check()
    np.testing.assert_array_equal(tail.time_seconds, [1800, 2100])
    # Five minutes each at doubled 8 and 2 mm/h over eight hectares.
    np.testing.assert_allclose(tail.balance.rain[-1], 2 * (0.008 + 0.002) * 80000 / 12)

    # Changing the inputs alone retains past rainfall and uses the absolute clock.
    trial = u.replace(slope_n=u.slope_n * 1.3)
    revised = warm_model.with_settings(river_dt=30)
    assert revised.settings.river_dt == 30 and warm_model.settings.river_dt == 25
    assert revised.settings.limit == 16 and revised.dt == model.dt
    depth = end.river_depth * 0.8
    changed, delta = revised.adjust_river_depth(end, river_depth=depth)
    forecast = revised.run(changed, trial, steps=2)
    forecast.check(delta)
    # Switching to 30 s trials and correcting the depths preserve the earlier peak.
    assert changed.max_river_attempts == forecast.end.max_river_attempts == 12
    np.testing.assert_allclose(forecast.balance.rain, warm.balance.rain[-1] + tail.balance.rain / 2)
    np.testing.assert_array_equal(changed.river_depth, depth)
    np.testing.assert_allclose(model.new_period(changed).storage_reference,
                               warm.balance.storage[-1] - 0.2 * warm.balance.river[-1])
    np.testing.assert_array_equal(doubled.slope_n, u.slope_n * factors)
    np.testing.assert_array_equal(doubled.rain, u.rain * 2)
    np.testing.assert_array_equal(end.river_depth[2], warm.gauge_depth[-1, 0])


@pytest.mark.parametrize("compiled", [False, True])
def test_small_depth_adjustments_preserve_volume_and_derivative(model, compiled):
    start = model.start()
    base = float(start.river_depth[1])
    area = 100.0 * 5.0  # Rectangular reach, m².

    def adjust(depth):
        h = start.river_depth.at[1].set(depth)
        updated, delta = model.adjust_river_depth(start, river_depth=h)
        return delta, updated.status

    evaluate = jax.value_and_grad(adjust, has_aux=True)
    if compiled:
        evaluate = jax.jit(evaluate)
    for depth in (base, np.nextafter(base, 0.0), np.nextafter(base, np.inf)):
        (delta, status), derivative = evaluate(jnp.float64(depth))
        status.check(delta, derivative)
        np.testing.assert_allclose(delta, (depth - base) * area, rtol=1e-14, atol=0)
        np.testing.assert_allclose(derivative, area, rtol=1e-14)

    # An identity update has zero volume but nonzero sensitivity to a change.
    forward = jax.jit(adjust) if compiled else adjust
    delta, tangent, status = jax.jvp(
        forward, (jnp.float64(base),), (jnp.float64(1.0),), has_aux=True)
    status.check(delta, tangent)
    assert delta == 0
    np.testing.assert_allclose(tangent, area, rtol=1e-14)


def test_signed_adjustments_preserve_balance(model):
    u = model.default_inputs
    first = model.run(model.start(), u, steps=2)
    first.check()
    end = first.end
    same, zero = model.adjust_river_depth(end, river_depth=end.river_depth)
    assert zero == 0
    for actual, expected in zip(jax.tree.leaves(same), jax.tree.leaves(end), strict=True):
        np.testing.assert_array_equal(actual, expected)

    # Each rectangular reach is 100 m long and 5 m wide.
    raised, added = model.adjust_river_depth(end, river_depth=end.river_depth.at[1].add(0.02))
    middle = model.run(raised, u, steps=1)
    middle.check()
    lowered, removed = model.adjust_river_depth(
        middle.end, river_depth=middle.end.river_depth.at[2].add(-0.005))
    np.testing.assert_allclose([added, removed, lowered.adjustment_volume], [10, -2.5, 7.5])
    assert lowered.step == 3
    assert lowered._core.rain == middle.balance.rain[-1] and lowered._core.out == middle.balance.outflow[-1]
    assert end.adjustment_volume == model.new_period(lowered).adjustment_volume == 0
    last = model.run(lowered, u, steps=1)
    last.check()
    water = last.balance
    np.testing.assert_allclose(water.storage, end.storage_reference + 7.5 + water.rain - water.outflow, atol=1e-10)
    np.testing.assert_allclose(water.residual, 0, atol=1e-10)


def test_piecewise_roughness_and_depth_derivatives(model):
    u = model.default_inputs

    def objective(x, reverse=False):
        m = model.with_settings(enable_reverse=reverse)
        warm = m.run(m.start(), u.replace(slope_n=u.slope_n * x[0]), steps=2)
        factors = jnp.where(model.slope_cells[:, 1] <= 2, x[1], 1.0)
        trial = u.replace(slope_n=u.slope_n * factors)
        before = m.run(m.new_period(warm.end), trial, steps=2)
        depth = before.end.river_depth.at[2].add(x[2])
        updated, _ = model.adjust_river_depth(before.end, river_depth=depth)
        after = m.run(updated, trial, steps=2)
        area = jnp.where(model.river_outlet, 0.0, model.river_storage_area)
        mean_depth = jnp.sum(after.end.river_depth * area) / jnp.sum(area)
        return before.discharge.mean() / 0.1 + mean_depth / 0.1, after

    x = jnp.array([1.1, 0.9, 0.002])
    (value, result), grad = jax.jit(jax.value_and_grad(
        lambda z: objective(z, True), has_aux=True))(x)
    result.check(value, grad)
    np.testing.assert_allclose(result.gauge_depth[-1, 0], result.end.river_depth[2])
    assert (np.abs(grad) > 1e-8).all()
    evaluate = jax.jit(objective)
    for direction, derivative in zip(jnp.eye(3), grad, strict=True):
        primal, tangent, window = jax.jvp(evaluate, (x,), (direction,), has_aux=True)
        window.check(primal, tangent)
        np.testing.assert_allclose(primal, value, rtol=1e-11)
        np.testing.assert_allclose(tangent, derivative, rtol=1e-8)
        plus, high = evaluate(x + direction * 1e-5)
        minus, low = evaluate(x - direction * 1e-5)
        high.check(plus)
        low.check(minus)
        np.testing.assert_allclose((plus - minus) / 2e-5, derivative, rtol=1e-5)
