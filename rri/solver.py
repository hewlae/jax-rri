"""Differentiable routing, surface–river exchange, and water accounting."""

from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import jax
from jax import lax
import jax.numpy as jnp

from rri.domain import CuiGraph

# Cash–Karp embedded Runge–Kutta pair.
STAGES = (
    (1 / 5,),
    (3 / 40, 9 / 40),
    (3 / 10, -9 / 10, 6 / 5),
    (-11 / 54, 5 / 2, -70 / 27, 35 / 27),
    (1631 / 55296, 175 / 512, 575 / 13824, 44275 / 110592, 253 / 4096),
)
FIFTH = (37 / 378, 0, 250 / 621, 125 / 594, 0, 512 / 1771)
FOURTH = (2825 / 27648, 0, 18575 / 48384, 13525 / 55296, 277 / 14336, 1 / 4)
ERR = tuple(f - g for f, g in zip(FIFTH, FOURTH, strict=True))
GRAVITY = 9.81
TRACE_COLUMNS = ("elapsed_s", "dt_s", "rejected", "scaled_error", "q1", "q2", "q3", "q4", "q5", "q6",
                 "endpoint_q", "reported_q", "depth_error_ratio", "absolute_depth_error_ratio", "flux_error_ratio")
RIVER_ACCURACY_FIELDS = ("elapsed_s", "attempted_dt_s", "depth_error_ratio", "flux_error_ratio", "river_attempts")
STORAGE_FIELDS = ("rain", "out", "storage", "balance", "slope", "river", "infiltration")


@dataclass(frozen=True)
class Settings:
    dt: int
    river_dt: int
    epsilon: float = 0.01
    limit: int = 7000
    absolute_error: bool = False
    step_scale: float = 1.0
    adjoint: bool = False
    checkpoint_steps: int = 24
    river_average: str = "legacy"
    river_flux_atol: float = 0.5
    river_flux_rtol: float | None = None


class State(NamedTuple):
    hs: jax.Array
    hr: jax.Array
    infiltrated: jax.Array
    rain: jax.Array
    out: jax.Array
    max_hs: jax.Array
    initial_storage: jax.Array
    step_limit_hit: jax.Array
    max_river_attempts: jax.Array
    max_slope_attempts: jax.Array
    max_balance_error: jax.Array
    min_step_accepts: jax.Array
    # Zero until the first failed external step; the state stays at its start.
    river_accuracy_step: jax.Array
    river_accuracy: jax.Array


class Observation(NamedTuple):
    discharge: jax.Array
    stage: jax.Array
    storage: jax.Array


def positive_power(x, exponent):
    positive = x > 0
    base = jnp.where(positive, x, 1.0)
    return jnp.where(positive, base ** exponent, 0.0)


def square_root(x):
    positive = x > 0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, x, 1.0)), 0.0)


def incident_sum(flow, edges, size):
    level = jnp.zeros(size, dtype=flow.dtype)
    return level.at[edges.source].add(-flow).at[edges.target].add(flow)


def slope_rates(surface, params, graph, *, return_flow=False):
    edges = graph.slope
    source, target = edges.source, edges.target
    depth = params.soil_depth
    bed = graph.elevation - depth
    storage_depth = depth * params.porosity
    porosity = jnp.where(params.porosity > 0, params.porosity, 1.0)
    level = bed + jnp.where(
        surface >= storage_depth, depth + surface - storage_depth, surface / porosity
    )
    gradient = (level[source] - level[target]) / edges.distance
    bed_drop = bed[source] - bed[target]
    gradient = jnp.where(edges.kinematic, jnp.maximum(bed_drop / edges.distance, 0.001), gradient)
    forwards = gradient >= 0
    donor = jnp.where(forwards, source, target)
    water = jnp.maximum(surface[donor] + jnp.minimum(jnp.where(forwards, bed_drop, -bed_drop), 0.0), 0.0)
    gradient = jnp.abs(gradient)
    n, ka, beta = params.slope_n[donor], params.ka[donor], params.beta[donor]
    da = jnp.where(ka > 0, storage_depth[donor], 0.0)
    dm = jnp.where(ka > 0, depth[donor] * params.matrix_porosity[donor], 0.0)
    safe_beta = jnp.where(beta > 0, beta, 1.0)
    vm = jnp.where(beta > 0, ka * gradient / safe_beta, 0.0)
    va = jnp.where(da > 0, ka * gradient, 0.0)
    matrix = vm * dm * positive_power(water / jnp.where(dm > 0, dm, 1.0), beta)
    macropore = vm * dm + va * (water - dm)
    overland = square_root(gradient) / n * positive_power(water - da, 5 / 3)
    unit_flow = jnp.where(water < dm, matrix, macropore + overland)
    flow = jnp.where(forwards, unit_flow, -unit_flow) * edges.width / graph.area
    if return_flow:
        return incident_sum(flow, edges, surface.size), flow
    return incident_sum(flow, edges, surface.size)


def river_area_ratio(graph):
    """Return the fraction of the grid cell occupied by the channel."""
    if isinstance(graph, CuiGraph):
        return graph.river_area * (1.0 / graph.area)
    return graph.river_area / graph.area


def river_storage_area(graph):
    """Return the effective storage area used for depth and error scaling."""
    if isinstance(graph, CuiGraph):
        return graph.area * river_area_ratio(graph)
    return graph.river_area


def river_volume(depth, graph):
    """Convert river depth (m) to volume (m³) in the CUI multiplication order."""
    return (depth * graph.area) * river_area_ratio(graph)


def river_depth(volume, graph):
    """Convert river volume (m³) to water depth (m)."""
    return volume / river_storage_area(graph)


def river_rates(volume, params, graph):
    edges = graph.river
    source, target = edges.source, edges.target
    bed = graph.elevation[graph.river_cell] - graph.bank_depth
    stage = river_depth(volume, graph)
    level = bed + stage
    bed_drop = bed[source] - bed[target]
    gradient = (level[source] - level[target]) / edges.distance
    gradient = jnp.where(edges.kinematic, jnp.maximum(bed_drop / edges.distance, 0.001), gradient)
    routing_outlet = graph.river_outlet if graph.river_routing_outlet is None else graph.river_routing_outlet
    gradient = jnp.where(routing_outlet[target], (level[source] - bed[target]) / edges.distance, gradient)
    forwards = gradient >= 0
    donor_stage = jnp.where(forwards, stage[source], stage[target])
    donor_level = jnp.where(forwards, level[source], level[target])
    receiving_bed = jnp.where(forwards, bed[target], bed[source])
    rising_bed = jnp.where(forwards, bed[source] < bed[target], bed[target] < bed[source])
    water = jnp.maximum(jnp.where(rising_bed, donor_level - receiving_bed, donor_stage), 0.0)
    section = edges.width * water
    radius = section / (edges.width + 2 * water)
    # Match the factor order observed in the reference ifx build for rectangular channels.
    flow = section * positive_power(radius, 2 / 3) * square_root(jnp.abs(gradient)) / params.river_n[source]
    flow = jnp.where(forwards, flow, -flow)
    # A promoted kinematic outlet can report flow to itself, with no net transfer.
    net_flow = jnp.where(source == target, 0.0, flow)
    # Lay out each edge's outflow and inflow together, following the CUI
    # edge traversal. Scatter addition order can depend on the JAX backend.
    cells = jnp.stack((source, target), axis=1).reshape(-1)
    transfers = jnp.stack((-net_flow, net_flow), axis=1).reshape(-1)
    rates = jnp.zeros(volume.size, dtype=net_flow.dtype).at[cells].add(transfers)
    return rates, jnp.zeros_like(volume).at[source].set(flow)


def crest_exchange(hs, stage, bank, crest, ratio, scale, *, with_blocked=False):
    """Depth transferred to river, positive from land, for a rectangular section."""
    river_top = stage - bank
    fall = (river_top < 0) & ((crest == 0) | (hs <= crest))
    blocked = (crest > 0) & (hs <= crest) & (river_top <= crest) & (river_top >= 0)
    from_river = (hs <= river_top) & (river_top >= crest)
    h1 = jnp.maximum(jnp.where(from_river, river_top, hs) - crest, 0.0)
    h2 = jnp.where(from_river, hs, river_top) - crest
    free = 0.35 * h1 * square_root(2 * GRAVITY * h1)
    submerged = 0.91 * h2 * square_root(2 * GRAVITY * (h1 - h2))
    free_overflow = jnp.where(h1 > 0, h2 <= (2 / 3) * h1, h2 < 0)
    overflow = jnp.where(free_overflow, free, submerged) * scale
    fall_depth = jnp.minimum((2 / 3) ** 1.5 * hs * square_root(GRAVITY * hs) * scale, hs)
    overflow = jnp.where(from_river, -jnp.minimum(overflow, h1 * ratio), jnp.minimum(overflow, h1))
    transfer = jnp.where(fall, fall_depth, jnp.where(blocked, 0.0, overflow))
    hs_new = hs - transfer
    river_top_new = river_top + transfer / ratio
    cross = jnp.where(from_river & ~fall, hs_new > river_top_new,
                      (river_top_new >= -1e-5) & (river_top_new > hs_new))
    equal_surface = (hs - river_top) * ratio / (1 + ratio)
    transfer = jnp.where(~blocked & cross, equal_surface, transfer)
    return (transfer, blocked) if with_blocked else transfer


def weighted(weights, vectors):
    return sum(weight * vector for weight, vector in zip(weights, vectors, strict=True) if weight)


def cash_karp(rhs, x, dt, *, weighted_output=False):
    rates = []
    extras = []
    for weights in ((), *STAGES):
        state = jnp.maximum(x + dt * weighted(weights, rates), 0) if weights else x
        rate, extra = rhs(state)
        rates.append(rate)
        extras.append(extra)
    return (
        jnp.maximum(x + dt * weighted(FIFTH, rates), 0),
        dt * weighted(ERR, rates),
        weighted(FIFTH, extras) if weighted_output else sum(extras) / len(extras),
        extras,
    )


# A fanout of 20 covers the default 7,000 trials in three nested loops.
_TRIAL_BLOCK = 20


@jax.custom_batching.custom_vmap
def _any_active(predicate):
    """Scalar block guard. Never use it to decide an individual trial."""
    return predicate


@_any_active.def_vmap
def _batched_any_active(_size, _batched, predicate):
    # A mapped cond becomes a select and would execute every inactive block.
    # Reduce only the Boolean guard, including any enclosing vmap axes.
    return _any_active(jnp.any(predicate)), False


def _reverse_trials(active, advance, initial, limit):
    """Group a static scan into checkpointed blocks, skipping completed subtrees.

    'active' checks the exact trial limit as well as time, so padding the last
    block cannot authorize an extra trial. Only the innermost loop advances
    the integrator, with a separate decision for each batch member.
    """
    def block(step, count, *, individual):
        def body(_, state):
            running = active(state)
            if not individual:
                running = _any_active(running)
            return lax.cond(running, step, lambda s: s, state)

        def run(state):
            return lax.fori_loop(0, count, jax.checkpoint(body), state)

        return run

    run = block(advance, min(limit, _TRIAL_BLOCK), individual=True)
    while limit > _TRIAL_BLOCK:
        limit = (limit + _TRIAL_BLOCK - 1) // _TRIAL_BLOCK
        run = block(run, min(limit, _TRIAL_BLOCK), individual=False)
    return run(initial)


def integrate(x, extra, rhs, error_scale, t0, dt_initial, dt_min, settings, *,
              river=False, trace_reach=None, return_accuracy=False, observe_slope=False, graph_size=0):
    """Advance one interval, optionally returning the rejected minimum-step diagnostics."""
    end = t0 + settings.dt
    weighted_output = river and settings.river_average == "runge-kutta"
    flux_control = river and settings.river_flux_rtol is not None

    def active(carry):
        in_progress = (carry[2] < end) & (carry[4] < settings.limit)
        return in_progress & (carry[-1][1] == 0) if flux_control else in_progress

    def advance(carry):
        values, integral, time, proposed, attempts, at_minimum, trace, sample_time, accuracy = carry
        dt = jnp.minimum(end - time, proposed)
        rate, rhs_aux = rhs(time + dt if river else sample_time)
        updated, error, aux, stages = cash_karp(rate, values, dt, weighted_output=weighted_output)
        if river and not weighted_output:
            aux = lax.cond(dt == dt_min, lambda _: rate(updated)[1], lambda _: aux, operand=None)
        error = error / error_scale
        depth_ratio = jnp.max(jnp.abs(error) if settings.absolute_error else error) / settings.epsilon
        flux_ratio = 0.0
        if flux_control:
            q5 = aux if weighted_output else weighted(FIFTH, stages)
            q4 = weighted(FOURTH, stages)
            allowed = settings.river_flux_atol + settings.river_flux_rtol * jnp.maximum(jnp.abs(q4), jnp.abs(q5))
            flux_ratio = jnp.max(jnp.abs(weighted(ERR, stages)) / allowed)
        scaled = jnp.maximum(depth_ratio, flux_ratio) if flux_control else depth_ratio
        if flux_control:
            scaled = jnp.where(jnp.isfinite(scaled), scaled, jnp.inf)
            accuracy = jnp.where(
                (scaled > 1) & (dt <= dt_min),
                jnp.array([time - t0, dt, depth_ratio, flux_ratio, attempts + 1]), accuracy,
            )
        reject = (scaled > 1) & ((dt > dt_min) | flux_control)
        reduction = jnp.maximum(0.9 * dt * jnp.maximum(scaled, 1.0) ** -0.25, 0.5 * dt)
        new_proposed = jnp.where(reject, jnp.maximum(reduction, dt_min), proposed)
        new_time = jnp.where(dt >= end - time, end, time + dt)
        if not river:
            # RRI selects rain before entering the slope trial loop. A retry
            # keeps that frame even if its shorter interval crosses a timestamp.
            next_dt = jnp.minimum(end - new_time, new_proposed)
            sample_time = jnp.where(reject, sample_time, new_time + next_dt)
        if observe_slope:
            trace = jnp.where(reject, trace, trace + dt * aux)
        if trace_reach is not None:
            endpoint = rate(updated)[1][trace_reach]
            row = jnp.array([time - t0, dt, reject, scaled, *(q[trace_reach] for q in stages),
                             endpoint, aux[trace_reach], depth_ratio, jnp.max(jnp.abs(error)) / settings.epsilon,
                             flux_ratio])
            trace = trace.at[attempts].set(row)
        return (
            jnp.where(reject, values, updated),
            jnp.where(reject, integral, integral + dt * (rhs_aux if observe_slope else aux + rhs_aux)),
            jnp.where(reject, time, new_time), new_proposed, attempts + 1,
            at_minimum + ((scaled > 1) & ~reject).astype(jnp.int32),
            trace, sample_time, accuracy,
        )

    trace = (jnp.zeros(graph_size, dtype=x.dtype) if observe_slope else
             None if trace_reach is None else jnp.zeros((settings.limit, len(TRACE_COLUMNS)), dtype=x.dtype))
    accuracy = jnp.zeros(len(RIVER_ACCURACY_FIELDS), dtype=x.dtype) if flux_control else None
    sample_time = None if river else t0 + jnp.minimum(end - t0, dt_initial)
    carry = (x, extra, t0, dt_initial, jnp.int32(0), jnp.int32(0), trace, sample_time, accuracy)
    if settings.adjoint:
        carry = _reverse_trials(active, advance, carry, settings.limit)
    else:
        carry = lax.while_loop(active, advance, carry)
    values, integral, time, _, attempts, at_minimum, trace, _, accuracy = carry
    result = (values, integral, time < end, attempts, at_minimum)
    if return_accuracy:
        result = (*result, accuracy)
    return (*result, trace) if trace_reach is not None or observe_slope else result


def initial_state(graph, depths):
    volume = river_volume(depths.river, graph)
    total = graph.area * jnp.sum(depths.slope + depths.infiltration) + jnp.sum(volume)
    zero = jnp.zeros((), dtype=volume.dtype)
    return State(depths.slope, depths.river, depths.infiltration, zero, zero, depths.slope,
                 total, jnp.bool_(False), jnp.int32(0), jnp.int32(0), zero, jnp.int32(0),
                 jnp.int32(0), jnp.zeros(len(RIVER_ACCURACY_FIELDS), dtype=volume.dtype))


def invalid_step(state, gauge_river):
    gauges = jnp.full(gauge_river.shape, jnp.nan, dtype=state.hs.dtype)
    storage = jnp.full((len(STORAGE_FIELDS),), jnp.nan, dtype=state.hs.dtype)
    return state, Observation(gauges, gauges, storage), jnp.full_like(state.hr, jnp.nan)


def advance(state, step, graph, params, forcing, gauge_river, settings, *, trace_reach=None, observe_slope=False, observation_graph=None):
    if trace_reach is not None and not 0 <= trace_reach < state.hr.size:
        raise ValueError("River trace index is out of range")
    step_args = (state, step, graph, params, forcing, gauge_river, settings)
    if settings.river_flux_rtol is None or not state.hr.size:
        return advance_step(*step_args, trace_reach=trace_reach, observe_slope=observe_slope, observation_graph=observation_graph)

    def already_failed(_):
        result = invalid_step(state, gauge_river)
        if observe_slope:
            return (*result, jnp.zeros(observation_graph.slope.source.shape, dtype=state.hs.dtype))
        if trace_reach is None:
            return result
        trace = jnp.zeros((settings.limit, len(TRACE_COLUMNS)), dtype=state.hs.dtype)
        return (*result, trace, jnp.int32(0))

    return lax.cond(state.step_limit_hit, already_failed,
                    lambda _: advance_step(*step_args, trace_reach=trace_reach, observe_slope=observe_slope, observation_graph=observation_graph), operand=None)


def advance_step(state, step, graph, params, forcing, gauge_river, settings, *, trace_reach, observe_slope=False, observation_graph=None):
    t0 = step.astype(state.hs.dtype) * settings.dt
    vr = river_volume(state.hr, graph)
    qr = jnp.zeros_like(vr)
    river_fail, river_attempts, river_minimum = jnp.bool_(False), jnp.int32(0), jnp.int32(0)
    flux_control = settings.river_flux_rtol is not None and bool(vr.size)
    if vr.size:
        def rhs_river(_):
            return partial(river_rates, params=params, graph=graph), 0.0
        routing = integrate(
            vr, qr, rhs_river, river_storage_area(graph), t0,
            min(settings.river_dt * settings.step_scale, settings.dt), 0.1, settings,
            river=True, trace_reach=trace_reach, return_accuracy=flux_control,
        )
        vr, qr, river_fail, river_attempts, river_minimum = routing[:5]
        qr = qr / settings.dt

    def finish(_):
        return finish_step(state, t0, graph, params, forcing, gauge_river, settings, vr, qr,
                           river_fail, river_attempts, river_minimum, observe_slope=observe_slope, observation_graph=observation_graph)

    if flux_control:
        accuracy = routing[5]

        def accuracy_failed(_):
            failed = state._replace(step_limit_hit=jnp.bool_(True), river_accuracy_step=step.astype(jnp.int32) + 1,
                                    river_accuracy=accuracy)
            result = invalid_step(failed, gauge_river)
            return (*result, jnp.zeros(observation_graph.slope.source.shape, dtype=state.hs.dtype)) if observe_slope else result

        result = lax.cond(accuracy[1] > 0, accuracy_failed, finish, operand=None)
    else:
        result = finish(None)
    return result if trace_reach is None else (*result, routing[-1], river_attempts)


def finish_step(state, t0, graph, params, forcing, gauge_river, settings, vr, qr,
                river_fail, river_attempts, river_minimum, *, observe_slope=False, observation_graph=None):

    def rhs_slope(time):
        idx = jnp.clip(jnp.searchsorted(forcing.times, time, side="left"), 1, len(forcing.times) - 1)
        rain = forcing.rain[idx]
        def rate(hs):
            if observe_slope:
                values = slope_rates(hs, params, graph)
                _, flow = slope_rates(hs, params, observation_graph, return_flow=True)
                return values + rain, flow
            return slope_rates(hs, params, graph) + rain, 0.0
        return rate, jnp.sum(rain) * graph.area

    slope_result = integrate(
        state.hs, jnp.zeros_like(state.rain), rhs_slope, 1.0, t0,
        settings.dt * settings.step_scale, 1.0, settings,
        observe_slope=observe_slope, graph_size=len(observation_graph.slope.source) if observe_slope else 0,
    )
    hs, rainfall, slope_fail, slope_attempts, slope_minimum = slope_result[:5]
    hr = river_depth(vr, graph)
    if hr.size:
        transfer, blocked = crest_exchange(
            hs[graph.river_cell], hr, graph.bank_depth, graph.levee,
            river_area_ratio(graph), 2 * settings.dt * graph.reach_length / graph.area, with_blocked=True,
        )
        hs = hs.at[graph.river_cell].add(-transfer)
        updated_volume = river_volume(hr, graph) + transfer * graph.area
        hr = jnp.where(blocked, hr, river_depth(updated_volume, graph))

    capacity = params.ksv * (1 + params.suction * params.porosity / jnp.maximum(state.infiltrated, 0.01))
    ceiling = jnp.where(params.ksv > 0, params.soil_depth * params.porosity, 0.0)
    infiltrated = jnp.where(state.infiltrated < ceiling, jnp.minimum(capacity * settings.dt, hs), 0.0)
    hs = hs - infiltrated
    infiltration = state.infiltrated + infiltrated

    vr = river_volume(hr, graph)
    out = state.out + jnp.sum(jnp.where(graph.slope_outlet, hs, 0)) * graph.area
    out = out + jnp.sum(jnp.where(graph.river_outlet, vr, 0))
    hs = jnp.where(graph.slope_outlet, 0, hs)
    hr = jnp.where(graph.river_outlet, 0, hr)
    vr = jnp.where(graph.river_outlet, 0, vr)
    rain = state.rain + rainfall
    slope_storage = jnp.sum(hs) * graph.area
    river_storage = jnp.sum(vr)
    infiltration_storage = jnp.sum(infiltration) * graph.area
    storage = slope_storage + river_storage + infiltration_storage
    residual = rain - out - storage + state.initial_storage
    last = State(
        hs, hr, infiltration, rain, out, jnp.maximum(state.max_hs, hs), state.initial_storage,
        state.step_limit_hit | river_fail | slope_fail, jnp.maximum(state.max_river_attempts, river_attempts),
        jnp.maximum(state.max_slope_attempts, slope_attempts),
        jnp.maximum(state.max_balance_error, jnp.abs(residual)),
        state.min_step_accepts + river_minimum + slope_minimum,
        state.river_accuracy_step, state.river_accuracy,
    )
    discharge = jnp.concatenate((qr, jnp.zeros(1, dtype=hs.dtype)))[gauge_river]
    stage = jnp.concatenate((hr, jnp.zeros(1, dtype=hs.dtype)))[gauge_river]
    values = jnp.stack((rain, out, storage, residual, slope_storage, river_storage, infiltration_storage))
    result = (last, Observation(discharge, stage, values), qr)
    return (*result, slope_result[5] / settings.dt) if observe_slope else result


@partial(jax.jit, static_argnames=("settings",))
def trajectory(state, steps, graph, params, forcing, gauge_river, settings):
    """Retain gauge series and storage; rematerialize step internals for the adjoint."""
    def body(carry, step):
        last, observed, _ = advance(carry, step, graph, params, forcing, gauge_river, settings)
        return last, observed
    if not settings.adjoint or len(steps) <= settings.checkpoint_steps:
        return lax.scan(jax.checkpoint(body), state, steps)

    block_size = settings.checkpoint_steps
    blocks = len(steps) // block_size
    stop = blocks * block_size

    def block(carry, block_steps):
        return lax.scan(jax.checkpoint(body), carry, block_steps)

    state, observed = lax.scan(jax.checkpoint(block), state, steps[:stop].reshape(blocks, block_size))
    observed = jax.tree.map(lambda values: values.reshape((stop, *values.shape[2:])), observed)
    state, tail = block(state, steps[stop:])
    return state, jax.tree.map(lambda front, end: jnp.concatenate((front, end), axis=0), observed, tail)


@partial(jax.jit, static_argnames=("settings", "trace_reach", "observe_slope"))
def snapshot_step(state, step, graph, params, forcing, gauge_river, settings, *, trace_reach=None, observe_slope=False, observation_graph=None):
    """Advance one external step, optionally recording one river reach at each RK attempt."""
    return advance(state, step, graph, params, forcing, gauge_river, settings, trace_reach=trace_reach, observe_slope=observe_slope, observation_graph=observation_graph)
