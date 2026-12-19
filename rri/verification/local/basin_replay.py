"""Condition the basin river comparison on each state recorded by ifx."""

import jax
import jax.numpy as jnp

from rri.solver import cash_karp, river_depth, river_rates

from .hydraulic import Gates, LIMITS


@jax.jit
def probe(volume, dt, graph, params, epsilon, minimum):
    """Record the production Cash–Karp calculations via their RHS, including each stage's input."""
    observations = []

    def rhs(state):
        rate, discharge = river_rates(state, params, graph)
        observations.append(jnp.stack((state, state / graph.river_area, rate, discharge)))
        return rate, discharge

    final, volume_error, average, _ = cash_karp(rhs, volume, dt)
    depth_error = volume_error / graph.river_area
    reported = jax.lax.cond(dt == minimum, lambda _: river_rates(final, params, graph)[1],
                            lambda _: average, operand=None)
    return (jnp.stack(observations), final, volume_error, depth_error, jnp.max(depth_error) / epsilon,
            reported, final / graph.river_area)


@jax.jit
def _rates_at_recorded_stages(volumes, graph, params):
    rate, flow = jax.vmap(river_rates, in_axes=(0, None, None))(volumes, params, graph)
    return river_depth(volumes, graph), rate, flow


def _flow_comparisons(ref, values, expected_flow):
    stages, _, _, _, _, flow, _ = values
    return (
        ("stage_net_rate", "net_rate", stages[:, 2], ref["stage"][:, 2]),
        ("stage_flow", "flow", stages[:, 3], ref["stage"][:, 3]),
        ("reported_flow", "flow", flow, expected_flow),
    )


def _from_attempt_start(ref, values, expected_flow):
    stages, volume, verr, herr, ratio, _, _ = values
    return (
        ("stage_volume", "volume", stages[:, 0], ref["stage"][:, 0]),
        ("stage_depth", "depth", stages[:, 1], ref["stage"][:, 1]),
        *_flow_comparisons(ref, values, expected_flow),
        ("updated_volume", "volume", volume, ref["volume"]),
        ("volume_error", "volume_error", verr, ref["volume_error"]),
        ("depth_error", "depth_error", herr, ref["depth_error"]),
        ("ratio", "ratio", ratio, ref["ratio"]),
    )


def _at_recorded_stage(ref, values):
    depth, rate, flow = values
    return (
        ("stage_depth", "depth", depth, ref["stage"][:, 1]),
        ("stage_net_rate", "net_rate", rate, ref["stage"][:, 2]),
        ("stage_flow", "flow", flow, ref["stage"][:, 3]),
    )


def _located(point, attempt, quantity):
    stage = point["index_1based"][0] if quantity.startswith("stage_") else None
    return {**attempt, "quantity": quantity, "stage_1based": stage, **point}


def _keep_maximum(summary, key, point, metric):
    if summary[key] is None or point[metric] > summary[key][metric]:
        summary[key] = point


class _Summary:
    def __init__(self, coords, area):
        self.coords = coords
        self.area = area
        self.stats = dict(attempts=0, rejected_attempts=0, compared_count=0, failed_count=0, failed_attempts=0,
                          invalid_comparisons=0, first_invalid_comparison=None,
                          first_failure=None, max_failure=None, quantities={})

    def add(self, attempt, comparisons):
        stats = self.stats
        stats["attempts"] += 1
        stats["rejected_attempts"] += attempt["rejected"]
        gate = Gates(None)
        failures = []
        valid = True
        for quantity, kind, actual, expected in comparisons:
            spec = LIMITS[kind]
            field = stats["quantities"].setdefault(
                quantity, dict(limit=kind, unit=spec["unit"], count=0, failed_count=0,
                               invalid_comparisons=0, max_absolute=None, max_normalized=None),
            )
            gate.compare(quantity, actual, expected, kind, coords=None if kind == "ratio" else self.coords,
                         area=self.area if "absolute_scale" in spec else None)
            gate.arrays.clear()
            row = gate.results.pop(quantity)
            if "reason" in row:
                valid = False
                stats["invalid_comparisons"] += 1
                field["invalid_comparisons"] += 1
                if stats["first_invalid_comparison"] is None:
                    stats["first_invalid_comparison"] = {
                        **attempt, "quantity": quantity, "reason": row["reason"],
                        "jax_shape": row["jax_shape"], "fortran_shape": row["fortran_shape"],
                        "first_jax_nonfinite_index_0based": next(iter(row["jax_nonfinite_indices_0based"]), None),
                        "first_fortran_nonfinite_index_0based": next(iter(row["fortran_nonfinite_indices_0based"]), None),
                    }
                continue
            stats["compared_count"] += row["count"]
            stats["failed_count"] += row["failed_count"]
            field["count"] += row["count"]
            field["failed_count"] += row["failed_count"]
            maximum = _located(row["max_normalized"], attempt, quantity)
            _keep_maximum(field, "max_absolute", _located(row["max_absolute"], attempt, quantity), "absolute_difference")
            _keep_maximum(field, "max_normalized", maximum, "ratio")
            if not row["passed"]:
                failures.append(_located(row["first_failure"], attempt, quantity))
                _keep_maximum(stats, "max_failure", maximum, "ratio")

        if failures or not valid:
            stats["failed_attempts"] += 1
        if failures and stats["first_failure"] is None:
            stats["first_failure"] = min(
                failures, key=lambda point: (point["stage_1based"] or float("inf"), point["index_1based"]),
            )


def same_state_replay(reference, graph, params, coords, *, epsilon, minimum, jax_trials=None):
    """Return diagnostic summaries using the original river geometry and trial inputs.

    Base comparisons use the ifx trial inputs, including retries, and direct
    rates use the ifx volume at each stage. If trial correspondence has been
    checked, supply jax_trials to compare the two input sources independently
    and together. All modes use the geometry reconstructed from the ifx trace.
    """
    if not reference:
        raise ValueError("Expected at least one recorded basin trial")
    base = ("from_attempt_start", "at_recorded_stage")
    paired = jax_trials is not None
    crossed = ("from_jax_volume", "from_jax_dt", "from_jax_attempt_start") if paired else ()
    modes = {mode: _Summary(coords, graph.river_area) for mode in base + crossed}
    pairs = zip(reference, jax_trials, strict=True) if paired else ((ref, None) for ref in reference)
    graph, params = jax.device_put((graph, params))
    for trial, (ref, candidate) in enumerate(pairs, start=1):
        dt = float(ref["dt"])
        attempt = dict(attempt_1based=trial, time_s=float(ref["time"]), dt_s=dt, rejected=bool(ref["rejected"]))
        expected_flow = ref["time_integral_times_six"] / (6 * dt)
        states = ref["stage"][:, 0]
        step = probe(states[0], dt, graph, params, epsilon, minimum)
        rates = _rates_at_recorded_stages(states, graph, params)
        if paired:
            jax_volume, jax_dt = candidate["volume"], float(candidate["dt"])
            inputs = ((jax_volume, dt), (states[0], jax_dt), (jax_volume, jax_dt))
            trials = tuple(probe(volume, duration, graph, params, epsilon, minimum) for volume, duration in inputs)
        else:
            inputs, trials = (), ()

        step, rates, trials = jax.device_get((step, rates, trials))
        modes["from_attempt_start"].add(attempt, _from_attempt_start(ref, step, expected_flow))
        modes["at_recorded_stage"].add(attempt, _at_recorded_stage(ref, rates))
        for mode, (_, duration), values in zip(crossed, inputs, trials, strict=True):
            location = {**attempt, "dt_s": duration, "reference_dt_s": dt}
            modes[mode].add(location, _flow_comparisons(ref, values, expected_flow))

    return {"paired_trials": paired, **{mode: summary.stats for mode, summary in modes.items()}}
