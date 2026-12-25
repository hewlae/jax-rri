"""Condition the basin river comparison on each state recorded by ifx."""

import jax
import jax.numpy as jnp
import numpy as np

from rri.solver import cash_karp, river_depth, river_rates, river_storage_area


def _trial(volume, dt, graph, params, epsilon, minimum, *, record):
    observations = []

    def rhs(state):
        rate, discharge = river_rates(state, params, graph)
        if record:
            observations.append(jnp.stack((state, state / river_storage_area(graph), rate, discharge)))
        return rate, discharge

    final, volume_error, average, _ = cash_karp(rhs, volume, dt)
    depth_error = volume_error / river_storage_area(graph)
    reported = jax.lax.cond(dt == minimum, lambda _: river_rates(final, params, graph)[1],
                            lambda _: average, operand=None)
    outputs = (final, volume_error, depth_error, jnp.max(depth_error) / epsilon,
               reported, final / river_storage_area(graph))
    return (jnp.stack(observations), *outputs) if record else outputs


@jax.jit
def _ordinary(volume, dt, graph, params, epsilon, minimum):
    return _trial(volume, dt, graph, params, epsilon, minimum, record=False)


@jax.jit
def probe(volume, dt, graph, params, epsilon, minimum):
    """Record the six production RHS evaluations in a separate compilation."""
    return _trial(volume, dt, graph, params, epsilon, minimum, record=True)


def checked_probe(gates, label, volume, dt, graph, params, epsilon, minimum):
    """Reject attribution if exposing stages changes any common trial output."""
    args = (volume, dt, graph, params, epsilon, minimum)
    ordinary, recorded = jax.device_get((_ordinary(*args), probe(*args)))
    names = ("volume", "volume_error", "depth_error", "ratio", "reported_flow", "depth")
    failed = []
    for name, normal, observed in zip(names, ordinary, recorded[1:], strict=True):
        if (normal.shape != observed.shape or normal.dtype != observed.dtype
                or not np.isfinite(normal).all() or normal.tobytes() != observed.tobytes()):
            failed.append(name)
    gates.require(label, not failed)
    if failed:
        gates.observations[label] = {"status": "inconclusive", "affected_outputs": failed}
    return recorded


@jax.jit
def _rates_at_recorded_stages(volumes, graph, params):
    rate, flow = jax.vmap(river_rates, in_axes=(0, None, None))(volumes, params, graph)
    return river_depth(volumes, graph), rate, flow


def check_same_state(gates, reference, graph, params, coords, *, epsilon, minimum):
    """Compare each recorded trial, including retries, at its start and at its recorded stages.

    Stage gates use (trial, stage, cell), per-cell outputs use (trial, cell),
    and the error ratio uses (trial,).
    """
    if not reference:
        raise ValueError("Expected at least one recorded basin trial")

    area = np.asarray(river_storage_area(graph))
    graph, params = jax.device_put((graph, params))
    # Keep each quantity contiguous on the host and share the reference stage
    # arrays between the two comparisons. Only one trial runs on device at a time.
    stage_reference = np.empty((4, len(reference), 6, area.size))
    stage_trial = np.empty_like(stage_reference)
    stage_recorded = np.empty_like(stage_reference[1:])
    updated, volume_error, depth_error, reported_flow = np.empty((4, len(reference), area.size))
    ratio = np.empty(len(reference))

    for i, ref in enumerate(reference):
        stage_reference[:, i] = ref["stage"].transpose(1, 0, 2)
        states = stage_reference[0, i]
        stages, end, verr, herr, error_ratio, flow, _ = checked_probe(
            gates, f"A_observer_unchanged_{i + 1}", states[0], float(ref["dt"]), graph, params, epsilon, minimum,
        )
        direct = _rates_at_recorded_stages(states, graph, params)
        stages, end, verr, herr, error_ratio, flow, direct = jax.device_get(
            (stages, end, verr, herr, error_ratio, flow, direct),
        )
        stage_trial[:, i] = stages.transpose(1, 0, 2)
        stage_recorded[:, i] = direct
        updated[i], volume_error[i], depth_error[i] = end, verr, herr
        ratio[i], reported_flow[i] = error_ratio, flow

    for name, actual, expected, kind, scale in (
        ("stage_volume", stage_trial[0], stage_reference[0], "volume", area),
        ("stage_depth", stage_trial[1], stage_reference[1], "depth", None),
        ("stage_net_rate", stage_trial[2], stage_reference[2], "net_rate", None),
        ("stage_flow", stage_trial[3], stage_reference[3], "flow", None),
        ("updated_volume", updated, np.stack([ref["volume"] for ref in reference]), "volume", area),
        ("volume_error", volume_error, np.stack([ref["volume_error"] for ref in reference]), "volume_error", area),
        ("depth_error", depth_error, np.stack([ref["depth_error"] for ref in reference]), "depth_error", None),
        ("ratio", ratio, np.array([ref["ratio"] for ref in reference]), "ratio", None),
        ("reported_flow", reported_flow,
         np.stack([ref["time_integral_times_six"] / (6 * ref["dt"]) for ref in reference]), "flow", None),
    ):
        gates.compare(f"A_trial_start_{name}", actual, expected, kind,
                      coords=None if kind == "ratio" else coords, area=scale)
    for name, actual, expected in zip(("depth", "net_rate", "flow"), stage_recorded, stage_reference[1:], strict=True):
        gates.compare(f"A_recorded_stage_{name}", actual, expected, name, coords=coords)
