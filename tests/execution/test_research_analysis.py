"""Numerical contracts for warm starts and river updates on a synthetic basin."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rri.research import prepare
from rri.verification.cases.synthetic import write_coupled_basin


@pytest.fixture
def model(tmp_path):
    return prepare(write_coupled_basin(tmp_path), gauges="downstream", limit=16)


def test_new_period_keeps_absolute_rain_clock_and_physical_state(model):
    factors = jnp.linspace(0.9, 1.2, len(model.slope_cells))
    start = model.start(slope_factor=factors, rain=model.rain * 2, river_dt=25)
    warm = model.run(start, 5)
    warm.check()
    end = warm.end
    fresh = model.start_from(end)
    assert fresh.next_step == 5 and fresh.river_dt == 25
    np.testing.assert_array_equal(fresh.slope_factor, factors)
    np.testing.assert_array_equal(fresh.rain, start.rain)
    for key in ("hs", "hr", "infiltrated"):
        np.testing.assert_array_equal(getattr(fresh.state, key), getattr(end.state, key))
    np.testing.assert_array_equal(fresh.state.max_hs, end.state.hs)
    assert fresh.state.rain == fresh.state.out == 0
    np.testing.assert_allclose(fresh.state.initial_storage, warm.storage[-1, 2])
    tail = model.run(fresh, 7)
    tail.check()
    np.testing.assert_array_equal(tail.time_seconds, [1800, 2100])
    # Five minutes each at doubled 8 and 2 mm/h over eight hectares.
    np.testing.assert_allclose(tail.end.state.rain, 2 * (0.008 + 0.002) * 80000 / 12)

    depth = end.state.hr * 0.8
    trial = model.start_from(end, slope_factor=1.3, rain=model.rain, river_depth=depth, river_dt=30)
    assert trial.river_dt == 30 and trial.slope_factor == 1.3
    np.testing.assert_array_equal(trial.rain, model.rain)
    np.testing.assert_array_equal(trial.state.hr, depth)
    np.testing.assert_allclose(trial.state.initial_storage, warm.storage[-1, 2] - 0.2 * warm.storage[-1, 5])
    np.testing.assert_array_equal(end.slope_factor, factors)
    np.testing.assert_array_equal(end.rain, start.rain)
    np.testing.assert_array_equal(end.state.hr[2], warm.stage[-1, 0])


def test_signed_adjustments_preserve_balance(model):
    first = model.run(model.start(), 2)
    first.check()
    end = first.end
    same, zero = model.adjust_river_depth(end, river_depth=end.state.hr)
    assert zero == 0
    for actual, expected in zip(jax.tree.leaves(same), jax.tree.leaves(end), strict=True):
        np.testing.assert_array_equal(actual, expected)

    # Each rectangular reach is 100 m long and 5 m wide.
    raised, added = model.adjust_river_depth(end, river_depth=end.state.hr.at[1].add(0.02))
    middle = model.run(raised, 3)
    middle.check()
    lowered, removed = model.adjust_river_depth(
        middle.end, river_depth=middle.end.state.hr.at[2].add(-0.005))
    np.testing.assert_allclose([added, removed, lowered.adjustment_volume], [10, -2.5, 7.5])
    assert lowered.next_step == 3
    assert lowered.state.rain == middle.end.state.rain and lowered.state.out == middle.end.state.out
    assert end.adjustment_volume == model.start_from(lowered).adjustment_volume == 0
    last = model.run(lowered, 4)
    last.check()
    rain, out, storage, balance = last.storage[-1, :4]
    np.testing.assert_allclose(storage, end.state.initial_storage + 7.5 + rain - out, atol=1e-10)
    np.testing.assert_allclose(balance, 0, atol=1e-10)


def test_piecewise_roughness_and_depth_derivatives(model):
    def objective(x, adjoint=False):
        warm = model.run(model.start(slope_factor=x[0]), 2, adjoint=adjoint)
        factors = jnp.where(model.slope_cells[:, 1] <= 2, x[1], 1.0)
        trial = model.start_from(warm.end, slope_factor=factors)
        before = model.run(trial, 4, adjoint=adjoint)
        depth = before.end.river_depth.at[2].add(x[2])
        updated, _ = model.adjust_river_depth(before.end, river_depth=depth)
        after = model.run(updated, 6, adjoint=adjoint)
        area = jnp.where(model.river_outlet, 0.0, model.river_storage_area)
        mean_depth = jnp.sum(after.end.river_depth * area) / jnp.sum(area)
        return before.discharge.mean() / 0.1 + mean_depth / 0.1, after

    x = jnp.array([1.1, 0.9, 0.002])
    (value, result), grad = jax.jit(jax.value_and_grad(
        lambda z: objective(z, True), has_aux=True))(x)
    result.check(value, grad)
    np.testing.assert_allclose(result.stage[-1, 0], result.end.state.hr[2])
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
