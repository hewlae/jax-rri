"""R03 first-step routing and drainage across river outlet types."""

from functools import partial
from pathlib import Path
import shutil

import numpy as np

from rri.casefiles import Control, inventory, load_grid, sha256_file

from .coupling_support import differences, read, replace_once

OUTLETS = {"explicit": (3, 0), "edge": (3, 1), "inactive": (2, 1)}
MODES = {"diffusion": 1, "kinematic": 0}
TRIALS = {f"{outlet}-{mode}": (col, direction, diffusion)
          for mode, diffusion in MODES.items() for outlet, (col, direction) in OUTLETS.items()}


def fixture(template, work, col, direction, diffusion):
    shutil.copytree(template, work)
    control = Control(work)
    for line, value in {8: 1, 10: 1, 11: 2, 12: 1, 13: 4, 20: diffusion, 25: 0, 28: 0, 38: 10,
                        39: 4, 40: 0, 41: 1, 42: 0, 43: 5, 44: 0, 99: 0}.items():
        control.set(line, value)
    control.set(51, 0, 1, 0, 0)
    control.save()
    header, base = load_grid(control.file(4))
    for line, pair in ((4, (11, 10.75)), (5, (11, 12)), (6, (1, direction))):
        layer = np.full(base.shape, -9999.0)
        layer[2, col:col + 2] = pair
        with control.file(line).open("w") as stream:
            for key, value in header.items():
                stream.write(f"{key} {value:.17g}\n")
            np.savetxt(stream, layer, fmt="%.17g" if line == 4 else "%d")
    depths = np.zeros(base.shape)
    depths[2, col:col + 2] = (0.75, 1.5)
    control.file(53).parent.mkdir(exist_ok=True)
    np.savetxt(control.file(53), depths, fmt="%.17g")
    control.file(3).write_text("0 1 1\n0\n3600 1 1\n0\n")
    (work / "out").mkdir()
    return inventory(work)


RIVER_FIELDS = ("start_depth", "start_volume", "routed_volume", "routed_depth", "discharge",
                "exchange_depth", "transfer", "end_depth")
SLOPE_FIELDS = ("start_slope", "routed_slope", "exchange_slope", "infiltration_slope", "end_slope")


def read_state(path):
    with path.open("rb") as stream:
        nr, ns = read(stream, 2, "<i4")
        if (nr, ns) != (2, 2):
            raise ValueError("Expected two packed river and slope cells")
        area, epsilon, minimum = read(stream, 3)
        river = read(stream, 2 * nr, "<i4").reshape(2, nr).T
        slope = read(stream, 2 * ns, "<i4").reshape(2, ns).T
        ratio = read(stream, nr)
        states = []
        fields = ("start_depth", "start_slope", "start_volume", "routed_volume", "routed_depth", "discharge",
                  "routed_slope", "exchange_depth", "exchange_slope", "transfer", "infiltration_slope",
                  "end_depth", "end_slope", "out")
        for step in (1,):
            if read(stream, 1, "<i4").item() != step:
                raise ValueError("Expected consecutive external steps")
            states.append({name: read(stream, nr if name in RIVER_FIELDS else ns if name in SLOPE_FIELDS else 1)
                           for name in fields})
        if stream.read(1):
            raise ValueError("Unexpected external-step data")
    return river, slope, area, ratio, epsilon, minimum, states


def read_rk(path, nr):
    result = []
    with path.open("rb") as stream:
        size = path.stat().st_size
        while stream.tell() < size:
            step = read(stream, 1, "<i4").item()
            time, dt = read(stream, 2)
            raw = read(stream, 12 * nr).reshape(6, 2, nr)
            error = read(stream, 1).item()
            final_volume = read(stream, nr)
            rejected = read(stream, 1, "<i4").item()
            next_dt, next_time = read(stream, 2)
            q_integral_times_six = read(stream, nr)
            result.append((step, time, dt, error, rejected, next_dt, next_time, raw, final_volume,
                           q_integral_times_six))
    return result


def record_jax():
    import jax
    from rri import solver

    path = Path(solver.__file__)
    """Return the production integrator with observations at statement boundaries."""
    source = path.read_text()
    depth_state = "    hr: jax.Array\n" in source
    entry = "river_volume(state.hr, graph)" if depth_state else "state.vr"
    start_depth = "state.hr" if depth_state else "state.vr / graph.river_area"
    exchange_anchor = "    if hr.size:\n        transfer, blocked" if depth_state else "    if vr.size:\n        transfer"
    exchange_depth = "hr" if depth_state else "vr / graph.river_area"
    routed_depth = "river_depth(vr, graph)" if depth_state else exchange_depth
    probes = (
        (exchange_anchor + " = crest_exchange(", "    records['routed_slope'] = hs\n"),
        ("    capacity = params.ksv",
         f"    records.update(exchange_slope=hs, exchange_depth={exchange_depth}, transfer=transfer)\n"),
        ("    out = state.out", "    records['infiltration_slope'] = hs\n"),
    )
    for anchor, capture in probes:
        source = replace_once(source, anchor, capture + anchor)
    source = replace_once(source,
                          "forcing, gauge_river, settings, *, trace_reach, observe_slope=False, observation_graph=None):\n    t0 =",
                          "forcing, gauge_river, settings, *, trace_reach, records, entry_volume, observe_slope=False, observation_graph=None):\n    t0 =")
    source = replace_once(source, f"    vr = {entry}\n",
                          f"    vr = {entry} if entry_volume is None else entry_volume\n"
                          "    records['start_volume'] = vr\n")
    source = replace_once(source,
                          "river_fail, river_attempts, river_minimum, observe_slope=observe_slope, observation_graph=observation_graph)\n\n    if flux_control:",
                          "river_fail, river_attempts, river_minimum, records, observe_slope=observe_slope, observation_graph=observation_graph)\n\n    if flux_control:")
    source = replace_once(source,
                          "river_fail, river_attempts, river_minimum, *, observe_slope=False, observation_graph=None):\n\n    def rhs_slope",
                          "river_fail, river_attempts, river_minimum, records, *, observe_slope=False, observation_graph=None):\n\n    def rhs_slope")
    source = replace_once(source, "    def finish(_):\n", f"""
    records.update(start_slope=state.hs, start_depth={start_depth},
                   routed_volume=vr, routed_depth={routed_depth}, discharge=qr)
    def finish(_):
""")
    namespace = {"__name__": __name__}
    exec(compile(source, str(path), "exec"), namespace)

    @partial(jax.jit, static_argnames=("settings", "hot"))
    def observe(state, step, graph, params, forcing, gauges, settings, hot, entry_volume=None):
        records = {}
        last, obs, flow, trace, count = namespace["advance_step"](
            state, step, graph, params, forcing, gauges, settings, trace_reach=hot, records=records,
            entry_volume=entry_volume)
        return (last, obs, flow), records, trace, count

    return observe



def observe_attempt(volume, dt, graph, params):
    import jax.numpy as jnp
    from rri import solver

    volumes = []

    def rhs(stage):
        volumes.append(stage)
        return solver.river_rates(stage, params, graph)

    end, _, _, flow = solver.cash_karp(rhs, volume, dt)
    return end, jnp.stack(volumes), jnp.stack(flow)


def compare_trial(work, inputs, observe, mode):
    import jax
    import jax.numpy as jnp
    from rri import solver
    from rri.domain import load_case

    if any(sha256_file(work / name) != expected for name, expected in inputs.items()):
        raise ValueError(f"Fixture inputs changed: {work}")
    case = load_case(work)
    graph, params = case.graph, case.params
    state = solver.initial_state(graph, case.initial)
    r, s, area, ratio, eps, minimum, (reference,) = read_state(work / "outer-state.bin")
    coordinates = np.column_stack(np.nonzero(case.slope_index >= 0)) + 1
    if not np.array_equal(s, coordinates) or not np.array_equal(r, s[graph.river_cell]):
        raise ValueError(f"Different coordinates: {work}")
    with (work / "outlet-mapping.bin").open("rb") as stream:
        nr = read(stream, 1, "<i4").item()
        if nr != 2:
            raise ValueError("Expected two mapped outlets")
        packed, targets, drained = read(stream, 3 * nr, "<i4").reshape(3, nr)
        if stream.read(1):
            raise ValueError("Unexpected outlet mapping bytes")
    promoted = not work.name.startswith("explicit-")
    if packed.tolist() != [1, 1 if promoted else 2] or targets.tolist() != [2, 2] or drained.tolist() != [1, 2]:
        raise ValueError(f"Unexpected reference outlet mapping: {work}")

    settings = solver.Settings(case.dt, case.river_dt)
    if eps != settings.epsilon or minimum != 0.1:
        raise ValueError("Different river step control constants")
    args = (state, jnp.int32(0), graph, params, case.forcing, case.gauge_river, settings)
    (last, obs, q), captured, trace, count = observe(*args, 0)
    ordinary = solver.snapshot_step(*args)
    f_attempts = read_rk(work / "outer-rk.bin", nr)
    trace = np.asarray(trace)[:int(count)]
    f_schedule = np.array([(time, dt, rejected) for _, time, dt, _, rejected, *_ in f_attempts])
    attempt_schedule_match = np.array_equal(trace[:, :3], f_schedule)
    if len(f_attempts) != 2 or len(trace) != 2 or np.any(f_schedule[:, 2]) or bool(last.step_limit_hit):
        raise ValueError(f"The two-trial fixture did not complete: {work}")

    entry_volume = solver.river_volume(state.hr, graph)
    native_start, jax_start = reference["start_volume"], entry_volume
    f_stages, f_flows, j_stages, j_flows = [], [], [], []
    attempt = jax.jit(observe_attempt)
    for idx, (_, _, dt, _, _, _, _, rows, final, _) in enumerate(f_attempts):
        f_stages.append(np.vstack((native_start, np.maximum(rows[:-1, 1], 0))))
        f_flows.append(rows[:, 0])
        native_start = final
        jax_start, stage, flows = attempt(jax_start, trace[idx, 1], graph, params)
        j_stages.append(np.asarray(stage))
        j_flows.append(np.asarray(flows))
    f_stages, f_flows, j_stages, j_flows = map(np.asarray, (f_stages, f_flows, j_stages, j_flows))
    reference_inflow = f_flows[0, 0, 0]
    reference_self = f_flows[0, 0, 1]
    if (reference_inflow < 0) != (promoted and mode == "diffusion"):
        raise ValueError("Expected downstream water depth to reverse the diffusion flow for a promoted outlet")
    if (reference_self > 0) != (promoted and mode == "kinematic"):
        raise ValueError("Expected a reported self-discharge for a promoted kinematic outlet")

    expected = {"rk_volume_m3": f_stages, "rk_flow_m3s": f_flows,
                "river_volume_before_exchange_m3": reference["routed_volume"],
                "reported_flow_m3s": reference["discharge"],
                "post_drain_river_m3": reference["end_depth"] * (area * ratio),
                "post_drain_slope_m": reference["end_slope"], "drained_total_m3": reference["out"]}
    measured = {"rk_volume_m3": j_stages, "rk_flow_m3s": j_flows,
                "river_volume_before_exchange_m3": captured["routed_volume"],
                "reported_flow_m3s": q, "post_drain_river_m3": solver.river_volume(last.hr, graph),
                "post_drain_slope_m": last.hs, "drained_total_m3": [last.out]}
    checks = {
        "binary64_start": np.asarray(entry_volume).tobytes() == reference["start_volume"].tobytes(),
        "two_matching_attempts": attempt_schedule_match,
        "jax_observation_effect_bitwise_equal": all(np.asarray(a).tobytes() == np.asarray(b).tobytes()
            for a, b in zip(jax.tree.leaves((last, obs, q)), jax.tree.leaves(ordinary), strict=True)),
        "fortran_observation_effect_bitwise_equal":
            (work / "outer-end.bin").read_bytes() == (work.with_name(work.name + "-quiet") / "outer-end.bin").read_bytes(),
        "jax_stage_trace_equal": bool(np.allclose(trace[:, 4:10], j_flows[:, :, 0], rtol=0, atol=1e-12)),
        "blocked_exchange": bool(np.all(reference["transfer"] == 0) and np.all(np.asarray(captured["transfer"]) == 0)),
        "drain_mask": np.array_equal(graph.river_outlet, drained == 2),
        "outlet_empty": bool(last.hr[1] == 0 and reference["end_depth"][1] == 0),
    }
    metrics = {key: differences(measured[key], value) for key, value in expected.items()}
    checks.update({key: entry["max_abs"] <= 1e-10 for key, entry in metrics.items()})
    row = {"coordinates_1based": r.tolist(), "fortran_domain_riv_idx": packed.tolist(),
           "fortran_domain_at_river": drained.tolist(), "fortran_downstream_1based": targets.tolist(),
           "jax_sources_1based": (graph.river.source + 1).tolist(), "jax_downstream_1based": (graph.river.target + 1).tolist(),
           "checks": checks, "differences": metrics, "first_fortran_flow": f_flows[0, 0].tolist(),
           "first_jax_flow": j_flows[0, 0].tolist(), "fortran_drained_m3": float(reference["out"][0]),
           "jax_drained_m3": float(last.out)}
    arrays = {"fortran_attempts": f_schedule, "jax_trace": trace, "coordinates": r,
              "fortran_routing_domain": packed, "fortran_drain_domain": drained}
    arrays.update({f"fortran_{key}": value for key, value in expected.items()})
    arrays.update({f"jax_{key}": np.asarray(value) for key, value in measured.items()})
    return row, arrays
