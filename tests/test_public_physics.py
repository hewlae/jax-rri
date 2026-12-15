"""Public synthetic checks for physical signs and differentiable quantities."""

import jax
import jax.numpy as jnp
import numpy as np

from rri.domain import Edges, Graph, Initial, Parameters, Forcing
from rri.runtime import configure_jax
from rri.solver import Settings, advance, crest_exchange, initial_state, river_depth, river_volume

configure_jax()


def _as_jax(tree):
    return jax.tree.map(lambda value: jnp.asarray(value) if isinstance(value, np.ndarray) else value, tree)


def _empty_edges():
    return Edges(*(np.array([], dtype=dtype) for dtype in (np.int32, np.int32, float, float, bool)))


def _graph(*, area=10.0, river_area=None, river_cell=()):
    river_cell = np.asarray(river_cell, dtype=np.int32)
    return Graph(
        elevation=np.zeros(1), slope_outlet=np.array([True]), slope=_empty_edges(),
        river_cell=river_cell, river_outlet=np.ones(len(river_cell), dtype=bool),
        river=_empty_edges(), bank_depth=np.ones(len(river_cell)),
        levee=np.zeros(len(river_cell)), reach_length=np.ones(len(river_cell)),
        river_area=np.asarray([] if river_area is None else river_area, dtype=float), area=area,
    )


def test_river_depth_volume_conversion_uses_reach_area():
    graph = _graph(river_area=[4.0], river_cell=[0])
    depths = jnp.array([1.25])
    volume = river_volume(depths, graph)
    np.testing.assert_allclose(volume, [5.0])
    np.testing.assert_allclose(river_depth(volume, graph), depths)


def test_crest_exchange_sign_and_zero_surface_difference():
    # With a zero crest and equal water surfaces there is no hydraulic head.
    args = tuple(map(jnp.asarray, (0.25, 0.5, 0.25, 0.0, 0.5, 1.0)))
    equal = crest_exchange(*args)
    np.testing.assert_allclose(equal, 0.0, atol=1e-12)

    land_higher = crest_exchange(*map(jnp.asarray, (0.8, 0.2, 0.2, 0.0, 0.5, 1.0)))
    river_higher = crest_exchange(*map(jnp.asarray, (0.1, 0.7, 0.2, 0.0, 0.5, 1.0)))
    assert float(land_higher) > 0.0
    assert float(river_higher) < 0.0


def test_forward_and_adjoint_step_loops_match_after_adaptive_retries():
    edge = Edges(np.array([0], dtype=np.int32), np.array([1], dtype=np.int32),
                 np.array([1.0]), np.array([1.0]), np.array([True]))
    graph = Graph(
        elevation=np.array([1.0, 0.0]), slope_outlet=np.array([False, True]), slope=edge,
        river_cell=np.array([], dtype=np.int32), river_outlet=np.array([], dtype=bool),
        river=_empty_edges(), bank_depth=np.array([]), levee=np.array([]), reach_length=np.array([]),
        river_area=np.array([]), area=1.0,
    )
    params = Parameters(
        slope_n=np.full(2, 0.04), river_n=np.array([]), soil_depth=np.zeros(2),
        porosity=np.zeros(2), ksv=np.zeros(2), suction=np.zeros(2),
        ka=np.zeros(2), matrix_porosity=np.zeros(2), beta=np.zeros(2),
    )
    forcing = Forcing(times=jnp.array([0.0, 100.0]), rain=jnp.zeros((2, 2)))
    initial = Initial(slope=np.array([0.2, 0.0]), river=np.array([]), infiltration=np.zeros(2))
    graph, params, initial = map(_as_jax, (graph, params, initial))
    state = initial_state(graph, initial)
    gauge = jnp.array([], dtype=jnp.int32)
    forward, _ = advance(state, jnp.int32(0), graph, params, forcing, gauge,
                         Settings(dt=100, river_dt=100, epsilon=1e-5, limit=500))[:2]
    adjoint, _ = advance(state, jnp.int32(0), graph, params, forcing, gauge,
                         Settings(dt=100, river_dt=100, epsilon=1e-5, limit=500, adjoint=True))[:2]
    assert int(forward.max_slope_attempts) > 1
    assert int(adjoint.max_slope_attempts) > 1
    assert not bool(forward.step_limit_hit)
    assert not bool(adjoint.step_limit_hit)
    assert np.isfinite(np.asarray(forward.hs)).all()
    assert np.isfinite(np.asarray(adjoint.hs)).all()
    assert np.isfinite(float(forward.out))
    assert np.isfinite(float(adjoint.out))
    assert float(forward.out) > 0.0
    assert float(adjoint.out) > 0.0
    np.testing.assert_allclose(forward.hs, adjoint.hs, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(forward.out, adjoint.out, rtol=1e-6, atol=1e-9)


def test_crest_exchange_autodiff_matches_centered_difference_in_smooth_branch():
    stage, bank, crest, ratio, scale = map(jnp.asarray, (0.1, 0.2, 0.0, 0.5, 0.2))
    surface = jnp.asarray(0.8)
    fn = lambda h: crest_exchange(h, stage, bank, crest, ratio, scale)
    autodiff = jax.grad(fn)(surface)
    delta = 1e-5
    finite_difference = (fn(surface + delta) - fn(surface - delta)) / (2 * delta)
    np.testing.assert_allclose(autodiff, finite_difference, rtol=2e-5, atol=1e-7)


def test_rain_free_outlet_routes_initial_surface_storage_to_outlet():
    graph = _as_jax(_graph(area=10.0))
    params = _as_jax(Parameters(*(np.zeros(1) for _ in Parameters._fields)))
    forcing = Forcing(times=jnp.array([0.0, 60.0]), rain=jnp.zeros((2, 1)))
    initial = _as_jax(Initial(slope=np.array([0.2]), river=np.array([]), infiltration=np.array([0.0])))
    state = initial_state(graph, initial)
    result, observation, _ = advance(
        state, jnp.int32(0), graph, params, forcing, jnp.array([], dtype=jnp.int32),
        Settings(dt=60, river_dt=60),
    )
    np.testing.assert_allclose(observation.storage[0], 0.0, atol=1e-12)  # rainfall
    np.testing.assert_allclose(observation.storage[1], 2.0, atol=1e-10)  # outlet volume
    np.testing.assert_allclose(observation.storage[2], 0.0, atol=1e-10)  # remaining water
    np.testing.assert_allclose(result.hs, [0.0], atol=1e-12)
    assert not bool(result.step_limit_hit)
