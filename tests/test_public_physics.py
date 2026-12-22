"""Public synthetic checks for physical signs and differentiable quantities."""

import jax
import jax.numpy as jnp
import numpy as np

from rri.domain import Edges, Graph, Initial, Parameters, Forcing
from rri.runtime import configure_jax
from rri.solver import Settings, advance, crest_exchange, initial_state, river_depth, river_rates, river_volume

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


def test_rectangular_manning_flow_and_roughness_gradient():
    # The single edge is oriented 0 -> 1. Either endpoint can supply water.
    edge = Edges(np.array([0], dtype=np.int32), np.array([1], dtype=np.int32),
                 np.array([20.0]), np.array([4.0]), np.array([False]))
    graph = Graph(
        elevation=np.zeros(2), slope_outlet=np.zeros(2, dtype=bool), slope=_empty_edges(),
        river_cell=np.array([0, 1], dtype=np.int32), river_outlet=np.zeros(2, dtype=bool),
        river=edge, bank_depth=np.ones(2), levee=np.zeros(2), reach_length=np.full(2, 20.0),
        river_area=np.full(2, 80.0), area=100.0,
    )
    params = Parameters(*(jnp.zeros(2) for _ in Parameters._fields))
    graph = _as_jax(graph)
    n = 0.035
    for depths, sign in (([1.5, 0.5], 1), ([0.5, 1.5], -1)):
        volume = river_volume(jnp.array(depths), graph)
        # A = b h, R = A / (b + 2 h), S = |h0 - h1| / L.
        section = 4.0 * 1.5
        radius = section / (4.0 + 2 * 1.5)
        expected = sign * section * radius ** (2 / 3) * np.sqrt(1.0 / 20.0) / n

        def flow(roughness):
            p = params._replace(river_n=jnp.full(2, roughness))
            return river_rates(volume, p, graph)[1][0]

        rates, _ = river_rates(volume, params._replace(river_n=jnp.full(2, n)), graph)
        np.testing.assert_allclose(flow(n), expected, rtol=1e-12)
        np.testing.assert_allclose(rates, [-expected, expected], rtol=1e-12)
        np.testing.assert_allclose(jnp.sum(rates), 0.0, atol=1e-12)
        np.testing.assert_allclose(jax.grad(flow)(n), -expected / n, rtol=1e-12)


def test_river_junction_accumulates_in_edge_order_on_cpu():
    # Edges 0 -> 2, 1 -> 2, 2 -> 3 have identical hydraulic factors.
    # The second tributary has a different roughness, so rounding depends
    # on when the matching inflow and outflow cancel.
    edges = Edges(np.array([0, 1, 2]), np.array([2, 2, 3]),
                  np.ones(3), np.full(3, 4.0), np.ones(3, dtype=bool))
    graph = Graph(
        elevation=np.array([2.0, 2.0, 1.0, 0.0]), slope_outlet=np.zeros(4, dtype=bool), slope=_empty_edges(),
        river_cell=np.arange(4), river_outlet=np.zeros(4, dtype=bool), river=edges,
        bank_depth=np.ones(4), levee=np.zeros(4), reach_length=np.ones(4), river_area=np.full(4, 8.0), area=10.0,
    )
    params = Parameters(*(np.zeros(4) for _ in Parameters._fields))
    roughness = np.array([0.03125, 0.03, 0.03125, 0.03125])
    params = params._replace(river_n=roughness)
    volume = np.full(4, 16.0)

    def rates_and_tangent(volume, params, graph):
        def rates(n):
            return river_rates(volume, params._replace(river_n=n), graph)

        return jax.jvp(rates, (params.river_n,), (params.river_n,))

    with jax.default_device(jax.devices("cpu")[0]):
        rates, flow = jax.jit(river_rates)(volume, params, graph)
        (jvp_rates, jvp_flow), (rate_tangent, flow_tangent) = jax.jit(rates_and_tangent)(volume, params, graph)

    expected_flow = 8.0 / roughness
    expected_flow[3] = 0.0
    np.testing.assert_allclose(flow, expected_flow, rtol=1e-12, atol=0)
    np.testing.assert_array_equal(rates, [-flow[0], -flow[1], (flow[0] + flow[1]) - flow[2], flow[2]])
    np.testing.assert_array_equal(jvp_rates, rates)
    np.testing.assert_array_equal(jvp_flow, flow)
    np.testing.assert_allclose(flow_tangent, -expected_flow, rtol=1e-12)
    np.testing.assert_allclose(
        rate_tangent, [expected_flow[0], expected_flow[1], -expected_flow[1], -expected_flow[2]], rtol=1e-12
    )


def test_crest_exchange_sign_and_zero_surface_difference():
    # With a zero crest and equal water surfaces there is no hydraulic head.
    args = tuple(map(jnp.asarray, (0.25, 0.5, 0.25, 0.0, 0.5, 1.0)))
    equal = crest_exchange(*args)
    np.testing.assert_allclose(equal, 0.0, atol=1e-12)

    land_higher = crest_exchange(*map(jnp.asarray, (0.8, 0.2, 0.2, 0.0, 0.5, 1.0)))
    river_higher = crest_exchange(*map(jnp.asarray, (0.1, 0.7, 0.2, 0.0, 0.5, 1.0)))
    assert float(land_higher) > 0.0
    assert float(river_higher) < 0.0


def _two_cell_slope(*, length=1.0, depth=0.2, duration=100.0):
    edge = Edges(np.array([0], dtype=np.int32), np.array([1], dtype=np.int32),
                 np.array([length]), np.array([length]), np.array([True]))
    graph = Graph(
        elevation=np.array([1.0, 0.0]), slope_outlet=np.array([False, True]), slope=edge,
        river_cell=np.array([], dtype=np.int32), river_outlet=np.array([], dtype=bool),
        river=_empty_edges(), bank_depth=np.array([]), levee=np.array([]), reach_length=np.array([]),
        river_area=np.array([]), area=length**2,
    )
    params = Parameters(
        slope_n=np.full(2, 0.04), river_n=np.array([]), soil_depth=np.zeros(2),
        porosity=np.zeros(2), ksv=np.zeros(2), suction=np.zeros(2),
        ka=np.zeros(2), matrix_porosity=np.zeros(2), beta=np.zeros(2),
    )
    forcing = Forcing(times=jnp.array([0.0, duration]), rain=jnp.zeros((2, 2)))
    initial = Initial(slope=np.array([depth, 0.0]), river=np.array([]), infiltration=np.zeros(2))
    graph, params, initial = map(_as_jax, (graph, params, initial))
    state = initial_state(graph, initial)
    return graph, params, forcing, state


def test_forward_and_adjoint_step_loops_match_after_adaptive_retries():
    graph, params, forcing, state = _two_cell_slope()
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


def test_adjoint_slope_roughness_gradient_after_retries():
    length, depth, duration = 50.0, 0.05, 600
    graph, params, forcing, state = _two_cell_slope(length=length, depth=depth, duration=duration)
    gauge = jnp.array([], dtype=jnp.int32)

    def run(log_factor, *, adjoint):
        scaled = params._replace(slope_n=params.slope_n * jnp.exp(log_factor))
        return advance(state, jnp.int32(0), graph, scaled, forcing, gauge,
                       Settings(dt=duration, river_dt=duration, epsilon=1e-5, limit=500, adjoint=adjoint))[0]

    def objective(log_factor):
        result = run(log_factor, adjoint=True)
        return result.out, result

    (value, reverse), gradient = jax.value_and_grad(objective, has_aux=True)(jnp.float64(0))
    base = run(0.0, adjoint=False)
    step = 1e-5
    minus, plus = (run(x, adjoint=False) for x in (-step, step))
    for result in (reverse, base, minus, plus):
        assert not bool(result.step_limit_hit)
        assert int(result.max_slope_attempts) > 1
        assert int(result.max_slope_attempts) == int(base.max_slope_attempts)
        assert int(result.min_step_accepts) == 0
        assert float(result.max_balance_error) < 1e-10
    np.testing.assert_allclose(value, base.out, rtol=1e-12)
    difference = (plus.out - minus.out) / (2 * step)
    assert float(difference) < 0.0
    np.testing.assert_allclose(gradient, difference, rtol=1e-6)

    # For a 1 m bed drop, dh/dt = -k h^(5/3). The continuous solution
    # checks the sensitivity independently of both time-stepping paths.
    k = np.sqrt(1 / length) / (length * float(params.slope_n[0]))
    final_depth = (depth**(-2 / 3) + 2 * k * duration / 3)**(-3 / 2)
    continuous_gradient = -length**2 * k * duration * final_depth**(5 / 3)
    np.testing.assert_allclose(gradient, continuous_gradient, rtol=1e-3)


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
