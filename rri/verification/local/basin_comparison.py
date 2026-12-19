"""Comparison of fixed and adaptive river steps from identical basin volumes."""

from functools import partial
from inspect import getsource

import jax
import jax.numpy as jnp
import numpy as np

from rri import solver
from rri.domain import load_case
from rri.solver import integrate, river_rates

from .basin_replay import probe, same_state_replay
from .coupling_support import differences, read
from .hydraulic import bitwise_tree, capture_control, river_trials, trace_trials


def read_geometry(path, expected):
    with path.open("rb") as f:
        nx, ny, rivers, slopes, dt, river_dt = read(f, 6, "<i4")
        if (ny, nx, rivers, slopes) != expected:
            raise ValueError(f"Unexpected native basin geometry size: {path}")
        dx, dy, area, length, roughness, epsilon, safety, exponent, minimum = read(f, 9)
        r_i, r_j, down, domain, diffusion, sections = read(f, 6 * rivers, "<i4").reshape(6, rivers)
        width, bank, levee, reach_length, bed, distance, ratio = read(f, 7 * rivers).reshape(7, rivers)
        s_i, s_j, s_domain = read(f, 3 * slopes, "<i4").reshape(3, slopes)
        if f.read(1):
            raise ValueError(f"Unexpected geometry data: {path}")
    return {
        "shape": (int(ny), int(nx)), "dt": int(dt), "river_dt": int(river_dt),
        "dx": dx, "dy": dy, "area": area, "length": length, "roughness": roughness,
        "epsilon": epsilon, "safety": safety, "exponent": exponent, "nominal_minimum": minimum,
        "river_coords": np.column_stack((r_i, r_j)), "slope_coords": np.column_stack((s_i, s_j)),
        "downstream": down - 1, "river_domain": domain, "slope_domain": s_domain,
        "diffusion": diffusion, "section": sections, "width": width, "bank": bank, "levee": levee,
        "length_by_reach": reach_length, "bed": bed, "distance": distance, "storage_area": area * ratio,
    }


def read_attempts(path, count):
    attempts = []
    with path.open("rb") as f:
        while f.tell() < path.stat().st_size:
            time, dt = read(f, 2)
            stage = read(f, 6 * 4 * count).reshape(6, 4, count)
            volume, volume_error, depth_error = read(f, 3 * count).reshape(3, count)
            ratio, = read(f, 1)
            rejected, = read(f, 1, "<i4")
            next_dt, next_time = read(f, 2)
            integration = read(f, count)
            attempts.append({
                "time": time, "dt": dt, "stage": stage, "volume": volume, "volume_error": volume_error,
                "depth_error": depth_error, "ratio": ratio, "rejected": bool(rejected),
                "next_dt": next_dt, "next_time": next_time, "time_integral_times_six": integration,
            })
    if not attempts:
        raise ValueError(f"Empty basin attempt stream: {path}")
    return attempts


@partial(jax.jit, static_argnames=("settings", "hot"))
def adaptive(volume, time, graph, params, settings, hot):
    def rhs(_):
        return partial(river_rates, params=params, graph=graph), 0.0

    return integrate(volume, jnp.zeros_like(volume), rhs, graph.river_area, time, float(settings.river_dt), 0.1,
                     settings, river=True, trace_reach=hot)


def a_capture(volume, t0, graph, params, settings, hot):
    log = {True: [], False: []}
    namespace = dict(vars(solver), log_trial=trace_trials(log))
    code = capture_control(getsource(solver.integrate))
    exec(compile(code, "<v1 river attempt capture>", "exec"), namespace)

    @partial(jax.jit, static_argnames=("settings", "hot"))
    def recorded(x, time, g, p, settings, hot):
        def rhs(_):
            return partial(solver.river_rates, params=p, graph=g), 0.0
        return namespace["integrate"](x, jnp.zeros_like(x), rhs, g.river_area, time,
                                      float(settings.river_dt), 0.1, settings, river=True, trace_reach=hot)

    result = recorded(volume, t0, graph, params, settings, hot)
    jax.effects_barrier()
    quiet = adaptive(volume, t0, graph, params, settings, hot)
    return result, log[True], bitwise_tree(result[:5], quiet[:5])


def a_fixed(gates, label, values, ref, coords, area, *, mandatory):
    stages, updated, verr, herr, ratio, flow, depth = map(np.asarray, values)
    rows = {
        "stage_volume": (stages[:, 0], ref["stage"][:, 0], "volume", area),
        "stage_depth": (stages[:, 1], ref["stage"][:, 1], "depth", None),
        "stage_net_rate": (stages[:, 2], ref["stage"][:, 2], "net_rate", None),
        "stage_flow": (stages[:, 3], ref["stage"][:, 3], "flow", None),
        "updated_volume": (updated, ref["volume"], "volume", area),
        "updated_depth": (depth, ref["end_depth"], "depth", None),
        "volume_error": (verr, ref["volume_error"], "volume_error", area),
        "depth_error": (herr, ref["depth_error"], "depth_error", None),
        "ratio": (ratio, ref["ratio"], "ratio", None),
        "reported_flow": (flow, ref["time_integral_times_six"] / (6 * ref["dt"]), "flow", None),
    }
    for name, (got, expected, kind, scale) in rows.items():
        key = f"{label}_{name}"
        if mandatory:
            gates.compare(key, got, expected, kind, coords=coords if name != "ratio" else None, area=scale)
        else:
            gates.observations[key] = differences(got, expected)
            gates.arrays[f"{key}_jax"], gates.arrays[f"{key}_fortran"] = got, expected
    for sign, test in (("negative", np.less), ("zero", np.equal), ("positive", np.greater)):
        mask = test(ref["stage"][0, 3], 0)
        if np.any(mask):
            gates.observations[f"{label}_first_flow_{sign}"] = differences(stages[0, 3, mask],
                                                                        ref["stage"][0, 3, mask], coords[mask])


def _head_drop(point, depths, native):
    """Reconstruct the signed head drop only on interior diffusive reaches."""
    stage, source = (i - 1 for i in point["index_1based"])
    target = int(native["downstream"][source])
    bed = native["bed"]
    if (not native["diffusion"][source] or not 0 <= target < len(bed)
            or target == source or native["river_domain"][target] == 2):
        return None

    def drop(depth):
        levels = bed[[source, target]] + depth[stage, [source, target]]
        return float(levels[0] - levels[1])

    return {
        "downstream_cell_1based": native["river_coords"][target].tolist(),
        "jax_m": drop(depths[0]), "fortran_m": drop(depths[1]),
    }


def check_a(root, meta, gates):
    case = load_case(root / "adaptive")
    raw = root / "fixed-1/river-geometry.bin"
    for name in ("fixed-60", "adaptive", "adaptive-end-only"):
        gates.require(f"A_{name}_native_geometry_identical", (root / name / raw.name).read_bytes() == raw.read_bytes())
    native = read_geometry(raw, (*case.shape, case.graph.river_cell.size, case.graph.elevation.size))
    graph = case.graph
    slope = np.column_stack(np.nonzero(case.slope_index >= 0)) + 1
    coords = slope[graph.river_cell]
    n = len(coords)
    edges = graph.river
    for label, got, expected in (
        ("shape", case.shape, native["shape"]), ("dt", case.dt, native["dt"]), ("river_dt", case.river_dt, native["river_dt"]),
        ("slope_coordinates", slope, native["slope_coords"]), ("river_coordinates", coords, native["river_coords"]),
        ("river_outlets", graph.river_outlet, (native["slope_domain"] == 2)[graph.river_cell]),
        ("slope_outlets", graph.slope_outlet, native["slope_domain"] == 2),
        ("downstream", edges.target, native["downstream"][edges.source]),
        ("kinematic", edges.kinematic, native["diffusion"][edges.source] == 0),
    ):
        gates.equal(f"A_grid_{label}", got, expected)
    routing_outlet = graph.river_outlet if graph.river_routing_outlet is None else graph.river_routing_outlet
    gates.equal("A_grid_river_routing_outlets", routing_outlet, native["river_domain"] == 2)
    gates.require("A_rectangular", not np.any(native["section"]))
    settings = solver.Settings(case.dt, case.river_dt)
    gates.equal("A_control_constants", (settings.epsilon, .9, -.25, .1),
                (native["epsilon"], native["safety"], native["exponent"], native["nominal_minimum"]))
    elevation = graph.elevation.copy()
    elevation[graph.river_cell] = native["bed"]
    shared = graph._replace(elevation=elevation, bank_depth=np.zeros(n), river_area=native["storage_area"],
                            river=edges._replace(distance=native["distance"][edges.source],
                                                 width=native["width"][edges.source]))
    params = case.params._replace(river_n=np.full(n, native["roughness"]))
    with np.load(root / "shared-state.npz", allow_pickle=False) as data:
        volume = data["state_vr"]
    t0, t1 = map(float, meta["interval_s"])
    hot = int(np.flatnonzero(np.all(coords == meta["hotspot_1based"], axis=1))[0])
    gates.arrays["A_river_coordinates"], gates.arrays["A_slope_coordinates"] = coords, slope
    gates.observations["A_hotspot_coordinate"] = coords[hot].tolist()

    def end(name):
        with (root / name / "river-end.bin").open("rb") as stream:
            time, = read(stream, 1)
            values = read(stream, 3 * n).reshape(3, n)
            if stream.read(1):
                raise ValueError(f"Unexpected A {name} endpoint size")
        return time, values

    for dt in (1, 60):
        label = f"A_fixed_{dt}"
        name = f"fixed-{dt}"
        ref, = read_attempts(root / name / "river-attempts.bin", n)
        time, (end_v, end_depth, _) = end(name)
        ref["end_depth"] = end_depth
        gates.require(f"{label}_initial_volume_bitwise", bitwise_tree(volume, ref["stage"][0, 0]))
        gates.equal(f"{label}_schedule", [ref["time"], ref["dt"], time], [t0, dt, t0 + dt])
        gates.equal(f"{label}_saved_proposal", ref["volume"], end_v, coords=coords)
        for variant, g, p, mandatory in (("shared", shared, params, True), ("native", graph, case.params, False)):
            values = probe(volume, float(dt), g, p, settings.epsilon, .1)
            a_fixed(gates, f"{label}_{variant}", values, ref, coords, g.river_area, mandatory=mandatory)

    ref = read_attempts(root / "adaptive/river-attempts.bin", n)
    time, (end_v, end_h, end_q) = end("adaptive")
    gates.require("A_adaptive_fortran_observer_unchanged",
                  (root / "adaptive/river-end.bin").read_bytes() == (root / "adaptive-end-only/river-end.bin").read_bytes())
    gates.require("A_adaptive_initial_volume_bitwise", bitwise_tree(volume, ref[0]["stage"][0, 0]))
    gates.equal("A_reference_end", time, t1)
    gates.observations["A_reference_attempts"] = len(ref)
    gates.observations["A_reference_rejected"] = sum(row["rejected"] for row in ref)
    gates.require("A_reference_completed", not ref[-1]["rejected"] and ref[-1]["next_time"] == t1)
    result, got, observer = a_capture(volume, t0, shared, params, settings, hot)
    v, integral, incomplete, count, _, _ = result
    gates.require("A_adaptive_jax_observer_unchanged", observer)
    gates.require("A_adaptive_finished", bool(got) and not bool(incomplete) and got[-1]["next_time"] == t1)
    gates.equal("A_adaptive_trial_count", (int(count), len(got)), (len(ref), len(ref)))
    river_trials(gates, "A_adaptive", got, ref, t0, .1)
    head_drops = {}
    for trial, (j, f) in enumerate(zip(got, ref), start=1):
        values = np.asarray(probe(j["volume"], j["dt"], shared, params, settings.epsilon, .1)[0])
        for field, idx, kind in (("volume", 0, "volume"), ("depth", 1, "depth"), ("net_rate", 2, "net_rate"), ("flow", 3, "flow")):
            gates.compare(f"A_attempt_{trial:02d}_stage_{field}", values[:, idx], f["stage"][:, idx],
                          kind, coords=coords, area=shared.river_area if kind == "volume" else None)
        label = f"A_attempt_{trial:02d}_stage_flow"
        check = gates.results[label]
        if check.get("first_failure") and np.isfinite(values[:, 1]).all() and np.isfinite(f["stage"][:, 1]).all():
            depths = values[:, 1], f["stage"][:, 1]
            head_drops[label] = {
                key: _head_drop(check[key], depths, native) for key in ("first_failure", "max_normalized")
            }
        gates.compare(f"A_attempt_{trial:02d}_updated_volume", j["updated_volume"], f["volume"], "volume",
                      coords=coords, area=shared.river_area)
        gates.compare(f"A_attempt_{trial:02d}_flow_selected", j["flow"], f["time_integral_times_six"] / (6 * f["dt"]),
                      "flow", coords=coords)
    gates.compare("A_adaptive_terminal_volume", v, end_v, "volume", coords=coords, area=shared.river_area)
    gates.compare("A_adaptive_terminal_depth", np.asarray(v) / shared.river_area, end_h, "depth", coords=coords)
    gates.compare("A_adaptive_mean_flow", np.asarray(integral) / case.dt, end_q, "flow", coords=coords)

    native_v, native_int, incomplete, count, _, native_trace = adaptive(volume, t0, graph, case.params, settings, hot)
    gates.observations["A_adaptive_native"] = {
        "attempts": int(count), "completed": not bool(incomplete),
        "terminal_volume": differences(native_v, end_v, coords),
        "terminal_depth": differences(np.asarray(native_v) / graph.river_area, end_h, coords),
        "mean_flow": differences(np.asarray(native_int) / case.dt, end_q, coords),
        "hotspot_mean_flow": [float(native_int[hot] / case.dt), float(end_q[hot])],
    }
    gates.arrays["A_adaptive_native_trace"] = np.asarray(native_trace)[:int(count)]
    gates.observations["A_shared_hotspot_mean_flow"] = [float(integral[hot] / case.dt), float(end_q[hot])]
    gates.observations["A_stage_flow_head_drops"] = head_drops
    # Pair attempts only when the trace identifies the same trials, including retries.
    pairing = ("A_reference_completed", "A_adaptive_finished", "A_adaptive_trial_count",
               "A_adaptive_time", "A_adaptive_next_time", "A_adaptive_reject")
    unmatched = [key for key in pairing if not gates.results[key]["passed"]]
    gates.observations["A_same_state_replay"] = {
        "unmatched_checks": unmatched,
        **same_state_replay(ref, shared, params, coords, epsilon=settings.epsilon, minimum=.1,
                            jax_trials=None if unmatched else got),
    }
