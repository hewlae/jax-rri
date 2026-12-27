"""Check coupled gauge sensitivities against ordinary forward simulations."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from rri.domain import load_case
from rri.execution import check_state, solve_small
from rri.runtime import configure_jax
from rri.solver import Settings
from rri.verification.cases.synthetic import (
    CELL_SIZE_M, RIVER_WIDTH_M, SYNTHETIC_BASINS, SYNTHETIC_CASE, write_coupled_basin,
)


def test_coupled_observation_gradients(tmp_path):
    configure_jax()
    case = load_case(write_coupled_basin(tmp_path).parent)
    upstream = case.gauge_river[0]
    initial_storage = SYNTHETIC_BASINS[SYNTHETIC_CASE].initial_storage_m3

    def losses(x, *, adjoint=False):
        params = case.params._replace(slope_n=case.params.slope_n * jnp.exp(x[0]))
        river = jnp.asarray(case.initial.river).at[upstream].add(x[1])
        initial = case.initial._replace(river=river)
        settings = Settings(case.dt, case.river_dt, limit=16, adjoint=adjoint)
        final, obs = solve_small(replace(case, initial=initial), settings, params)
        # Fixed synthetic targets of 0.1 m³/s and 0.1 m at both gauges.
        flow_loss = jnp.mean((obs.discharge / 0.1 - 1) ** 2)
        depth_loss = jnp.mean((obs.stage / 0.1 - 1) ** 2)
        return jnp.stack((flow_loss, depth_loss)), (final, obs)

    def checked(x, result):
        loss, (final, obs) = result
        check_state(final)
        assert np.isfinite(loss).all() and all(np.isfinite(field).all() for field in obs)
        expected = initial_storage + CELL_SIZE_M * RIVER_WIDTH_M * x[1]
        np.testing.assert_allclose(final.initial_storage, expected, rtol=1e-12)
        assert final.max_balance_error < 1e-9
        return loss, obs

    def forward(x):
        return checked(x, losses(x))

    x = jnp.zeros(2)
    value, pullback, aux = jax.vjp(lambda z: losses(z, adjoint=True), x, has_aux=True)
    _, observed = checked(x, (value, aux))
    reference, normal = forward(x)
    np.testing.assert_allclose(value, reference, rtol=5e-12)
    np.testing.assert_allclose(observed.discharge, normal.discharge, rtol=5e-12, atol=1e-12)
    np.testing.assert_allclose(observed.stage, normal.stage, rtol=5e-12, atol=1e-12)
    # Rows select loss terms, columns select controls.
    jacobian = jnp.stack([pullback(row)[0] for row in jnp.eye(2)])
    assert np.isfinite(jacobian).all() and (np.abs(jacobian) > 1e-5).all()
    for direction, derivative in zip(jnp.eye(2), jacobian.T, strict=True):
        primal, tangent, aux = jax.jvp(losses, (x,), (direction,), has_aux=True)
        checked(x, (primal, aux))
        np.testing.assert_allclose(primal, reference, rtol=5e-12)
        np.testing.assert_allclose(tangent, derivative, rtol=1e-9, atol=1e-12)
        for width in (1e-4, 1e-5, 1e-6):
            delta = width * direction
            plus, _ = forward(x + delta)
            minus, _ = forward(x - delta)
            difference = (plus - minus) / (2 * width)
            np.testing.assert_allclose(derivative, difference, rtol=1e-6,
                                       err_msg=f"{direction=}, {width=}")
