"""Check adaptive river-mode sensitivities on an independent synthetic system."""

import jax
import jax.numpy as jnp
import numpy as np

from rri.runtime import configure_jax
from rri.solver import Settings, integrate

configure_jax()


def test_adaptive_step_selection_changes_legacy_average_gradient():
    """u' = -u sets the shared steps. Observe the average and endpoint of v' = 1."""
    epsilon = 2e-4

    def run(a, *, adjoint=False):
        def rhs(_time):
            def rates(x):
                return jnp.array([-x[0], 1.0]), x[1]

            return rates, 0.0

        settings = Settings(dt=1, river_dt=1, epsilon=epsilon, limit=16, adjoint=adjoint)
        return integrate(jnp.array([a, 1.0]), jnp.float64(0), rhs, jnp.ones(2),
                         0.0, 1.0, 0.1, settings, river=True)

    a = jnp.float64(1)
    # Cash–Karp fifth minus fourth order for u(0)=a over a unit step is E*a.
    # After one rejection the accepted intervals are h and 1-h. The six stage
    # times average to 119/240, so each interval contributes -dt**2/240.
    error_coefficient = 1939 / 4915200
    h = 0.9 * (epsilon / (error_coefficient * float(a))) ** 0.25
    expected = 1.5 - (h**2 + (1 - h)**2) / 240
    derivative = h * (2 * h - 1) / (480 * float(a))

    def checked(value, *, adjoint=False):
        state, average, incomplete, attempts, min_step_accepts = run(value, adjoint=adjoint)
        assert not bool(incomplete)
        assert int(attempts) == 3  # One rejection and two accepted steps.
        assert int(min_step_accepts) == 0
        np.testing.assert_allclose(state[1], 2.0, rtol=0, atol=1e-14)
        return np.array([average, state[1]])

    def outputs(value, *, adjoint=False):
        state, average, *_ = run(value, adjoint=adjoint)
        return jnp.stack((average, state[1]))

    for adjoint in (False, True):
        np.testing.assert_allclose(checked(a, adjoint=adjoint), [expected, 2.0], rtol=1e-13)
    forward = jax.jacfwd(outputs)(a)
    reverse = jax.jacrev(lambda value: outputs(value, adjoint=True))(a)
    for gradient in (forward, reverse):
        np.testing.assert_allclose(gradient, [derivative, 0.0], rtol=1e-10, atol=1e-14)

    for width in (1e-4, 1e-5, 1e-6):
        difference = (checked(a + width) - checked(a - width)) / (2 * width)
        np.testing.assert_allclose(difference, [derivative, 0.0], rtol=1e-6,
                                   atol=2 * np.finfo(float).eps / width)
