"""Check adjoint sensitivities and exchange boundary derivatives."""

import jax
import jax.numpy as jnp
import numpy as np

from ...execution import check_state, solve_small
from ...solver import crest_exchange


def verify_zero_exchange_head():
    wet = 2.0 ** -25
    depths = jnp.array([[0.0, -wet], [0.0, 0.0], [0.0, wet], [wet, 0.0], [wet, wet]])

    def unleveed_flux(depths):
        return crest_exchange(depths[0], 1.0 + depths[1], 1.0, 0.0, 0.25, 1.0)

    flux, gradient = map(np.asarray, jax.vmap(jax.value_and_grad(unleveed_flux))(depths))
    return {
        "slope_and_river_top_m": np.asarray(depths).tolist(),
        "exchange_m": flux.tolist(),
        "depth_gradient": gradient.tolist(),
        "passed": bool(np.isfinite(gradient).all() and np.array_equal(np.sign(flux), [0, 0, -1, 1, 0])),
    }


def verify_finite_difference(case, settings):
    def loss(log_factors):
        params = case.params._replace(
            slope_n=case.params.slope_n * jnp.exp(log_factors[0]),
            ksv=case.params.ksv * jnp.exp(log_factors[1]),
        )
        last, _ = solve_small(case, settings, params)
        return last.out / last.rain

    x = jnp.array([0.071, -0.121])
    params = case.params._replace(
        slope_n=case.params.slope_n * jnp.exp(x[0]), ksv=case.params.ksv * jnp.exp(x[1])
    )
    last, _ = solve_small(case, settings, params)
    check_state(last)
    value_grad, grad = jax.value_and_grad(loss)(x)
    differences = {}
    for width in (1e-4, 1e-5, 1e-6):
        directions = np.eye(len(x)) * width
        differences[str(width)] = [
            float((loss(x + bump) - loss(x - bump)) / (2 * width)) for bump in directions
        ]
    expected = np.asarray(differences[str(1e-5)])
    grad = np.asarray(grad)
    grad_pass = bool(np.allclose(grad, expected, rtol=3e-4, atol=1e-7))
    return {
        "parameters": ["log slope roughness multiplier", "log infiltration conductivity multiplier"],
        "objective": "cumulative outlet/rain", "objective_value": float(value_grad),
        "gradient": grad.tolist(), "central_differences": differences,
        "relative_error_at_1e-5": (np.abs(grad - expected) / np.maximum(np.abs(expected), 1e-12)).tolist(),
        "rtol": 3e-4, "atol": 1e-7, "passed": grad_pass,
    }


def verify_levee_boundary():
    crest = 0.06
    offsets = np.array([-1e-4, 0.0, 1e-4])
    def flux(offset):
        return crest_exchange(0.01, 0.8 + crest + offset, 0.8, crest, 0.05, 2.0)
    fluxes = np.asarray(jax.vmap(flux)(offsets))
    slopes = np.asarray(jax.vmap(jax.grad(flux))(offsets))
    crest_pass = bool(np.isfinite(slopes).all() and np.allclose(fluxes[:2], 0, atol=1e-15) and fluxes[2] < 0)
    return {
        "offset_m": offsets.tolist(), "exchange_m": fluxes.tolist(), "derivative": slopes.tolist(), "passed": crest_pass,
    }
