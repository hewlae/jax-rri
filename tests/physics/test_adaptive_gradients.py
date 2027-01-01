"""Check adaptive river-mode sensitivities on an independent synthetic system."""

import jax
import jax.numpy as jnp
import numpy as np

from rri.runtime import configure_jax
from rri.solver import Settings, integrate

configure_jax()


def decay_and_clock(a, settings):
    """u' = -u sets the shared steps. Observe the integral and endpoint of v' = 1."""
    def rhs(_time):
        def rates(x):
            return jnp.array([-x[0], 1.0]), x[1]

        return rates, 0.0

    return integrate(jnp.array([a, 1.0]), jnp.float64(0), rhs, jnp.ones(2),
                     0.0, 1.0, 0.1, settings, river=True)


def test_adaptive_step_selection_changes_legacy_average_gradient():
    epsilon = 2e-4

    def run(a, *, adjoint=False):
        settings = Settings(dt=1, river_dt=1, epsilon=epsilon, limit=16, adjoint=adjoint)
        return decay_and_clock(a, settings)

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


def test_retries_across_blocks_keep_individual_stopping_times_and_derivatives():
    """The same system over 310 s needs 310, 410 or 453 attempts."""
    duration = 310
    epsilon = 2e-4

    def simulate(a, limit=Settings.limit):
        settings = Settings(duration, 1, epsilon=epsilon, limit=limit, adjoint=True)
        _, total, failed, attempts, _ = decay_and_clock(a, settings)
        return total, (failed, attempts)

    # 0.25 accepts the initial step. The other two reject once, then keep
    # h(a) for n full steps and finish with a remainder r = duration - n*h.
    # Sum of the legacy integrals = T + T²/2 - (n*h² + r²)/240.
    inputs = jnp.array([[0.25, 1.0], [1.5, 0.25]])
    a = np.asarray(inputs)
    h = np.minimum(1.0, 0.9 * (epsilon / ((1939 / 4915200) * a)) ** 0.25)
    n = np.floor(duration / h)
    r = duration - n * h
    expected = duration + duration**2 / 2 - (n * h**2 + r**2) / 240
    derivative = np.where(h == 1, 0, n * h * (h - r) / (480 * a))

    batch = jax.vmap(jax.vmap(jax.value_and_grad(simulate, has_aux=True)))
    (total, (failed, attempts)), gradient = jax.jit(batch)(inputs)
    np.testing.assert_array_equal(attempts, [[310, 410], [453, 310]])
    assert not np.any(failed)
    np.testing.assert_allclose(total, expected, rtol=1e-13)
    # Terms of order T² cancel in the derivative of the integral.
    np.testing.assert_allclose(gradient, derivative, rtol=1e-8, atol=1e-12)

    def summed(population):
        return jax.vmap(simulate)(population)[0].sum()

    combined = jax.jit(jax.grad(summed))(inputs.ravel())
    np.testing.assert_allclose(combined, gradient.ravel(), rtol=1e-10, atol=1e-12)

    # Finishing on the last trial is valid. Padding a partial block must
    # neither rescue an unfinished member nor invalidate its neighbours.
    for limit in (409, 410):
        _, (failed, attempts) = jax.vmap(lambda a: simulate(a, limit))(inputs.ravel())
        np.testing.assert_array_equal(attempts, [310, limit, limit, 310])
        np.testing.assert_array_equal(failed, [False, limit == 409, True, False])


def test_rejection_at_minimum_step_stops_even_with_trials_left():
    for adjoint in (False, True):
        settings = Settings(1, 1, epsilon=1e-11, adjoint=adjoint, river_flux_rtol=0.0)
        state, total, failed, attempts, accepted_minimum = decay_and_clock(jnp.float64(1), settings)
        assert bool(failed)
        assert int(attempts) == 5  # 1, 0.5, 0.25, 0.125, 0.1 seconds.
        assert int(accepted_minimum) == 0
        np.testing.assert_array_equal(state, [1.0, 1.0])
        assert float(total) == 0.0
