"""Read outer-step observations and compare them to the current JAX solver."""

from collections import namedtuple
from functools import partial
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from rri import solver
from rri.solver import river_storage_area
from rri.domain import Graph, load_case
from .basin_replay import checked_probe
from .hydraulic import bitwise_tree, capture_control, river_trials, trace_trials
from .coupling_support import differences, read, replace_once


RIVER_FIELDS = ("start_depth", "start_volume", "routed_volume", "routed_depth", "discharge",
                "exchange_depth", "transfer", "end_depth")
SLOPE_FIELDS = ("start_slope", "routed_slope", "exchange_slope", "infiltration_slope", "end_slope")
SharedConversionGraph = namedtuple("SharedConversionGraph", (*Graph._fields, "area_ratio"))


def record_jax(path, *, forcing_log=None, slope_log=None, trial_log=None, trial_location=False):
    """Return the production integrator with observations at statement boundaries."""
    source = path.read_text()
    entry = "river_volume(state.hr, graph)"
    start_depth = "state.hr"
    exchange_anchor = "    if hr.size:\n        transfer, blocked"
    exchange_depth = "hr"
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
                   routed_volume=vr, routed_depth=vr / river_storage_area(graph), discharge=qr)
    def finish(_):
""")
    namespace = {"__name__": __name__}
    if trial_log is not None:
        source = capture_control(source, location=trial_location)
        namespace["log_trial"] = trace_trials(trial_log, location=trial_location)
    if forcing_log is not None and slope_log is not None:
        for anchor, code in (
            ("        rain = forcing.rain[idx]\n",
             "        jax.debug.callback(log_forcing, idx, rain, ordered=True)\n"),
            ("        reject = (scaled > 1) & ((dt > dt_min) | flux_control)\n",
             "        if not river:\n            jax.debug.callback(log_slope, time, dt, scaled, reject, ordered=True)\n"),
        ):
            source = replace_once(source, anchor, anchor + code)
        namespace.update(log_forcing=lambda *values: forcing_log.append(tuple(map(np.asarray, values))),
                         log_slope=lambda *values: slope_log.append(tuple(map(np.asarray, values))))
        anchor = "    infiltration = state.infiltrated + infiltrated\n"
        source = replace_once(source, anchor, anchor + "    records['infiltration'] = infiltration\n")
    exec(compile(source, str(path), "exec"), namespace)

    @partial(jax.jit, static_argnames=("settings", "hot"))
    def observe(state, step, graph, params, forcing, gauges, settings, hot, entry_volume=None):
        records = {}
        last, obs, flow, trace, count = namespace["advance_step"](
            state, step, graph, params, forcing, gauges, settings, trace_reach=hot, records=records,
            entry_volume=entry_volume)
        return (last, obs, flow), records, trace, count

    return observe


def read_state(path, steps=2, *, first_step=1):
    with path.open("rb") as stream:
        nr, ns = read(stream, 2, "<i4")
        area, epsilon, minimum = read(stream, 3)
        river = read(stream, 2 * nr, "<i4").reshape(2, nr).T
        slope = read(stream, 2 * ns, "<i4").reshape(2, ns).T
        ratio = read(stream, nr)
        states = []
        fields = ("start_depth", "start_slope", "start_volume", "routed_volume", "routed_depth", "discharge",
                  "routed_slope", "exchange_depth", "exchange_slope", "transfer", "infiltration_slope",
                  "end_depth", "end_slope", "out")
        for step in range(first_step, steps + 1):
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


@jax.jit
def probe_clamps(volume, dt, graph, params):
    """Observe stage volumes passed to the production river RHS."""
    stages = []

    def rhs(state):
        stages.append(state)
        return solver.river_rates(state, params, graph)

    updated, error, _, _ = solver.cash_karp(rhs, volume, dt)
    return jnp.stack((*stages[1:], updated)), jnp.max(error / river_storage_area(graph))


def shared_conversion_solver(source, output):
    """Give the two ratio consumers the exact operands from Fortran, as in U."""
    text = source.read_text()
    text = replace_once(text, "(depth * graph.area) * river_area_ratio(graph)", "(depth * graph.area) * graph.area_ratio")
    text = replace_once(text, "river_area_ratio(graph),", "graph.area_ratio,")
    path = output / "shared-conversion-solver.py"
    with path.open("x") as stream:
        stream.write(text)
    return path, SimpleNamespace(**run_path(str(path)))


def compare_depth(root, shared_conversion):
    source = Path(solver.__file__)
    output = root / ("shared" if shared_conversion else "native")
    output.mkdir()
    runtime = solver
    if shared_conversion:
        source, runtime = shared_conversion_solver(source, output)
    observe = record_jax(source)
    volume_from_depth = jax.jit(runtime.river_volume)
    all_trials = {}
    failures = []
    for name in ("blocked", "exchange"):
        work = root / name
        case = load_case(work)
        r, s, area, ratio, eps, minimum, originals = read_state(work / "outer-state.bin")
        topology = np.column_stack(np.nonzero(case.slope_index >= 0)) + 1
        if not np.array_equal(s, topology) or not np.array_equal(r, s[case.graph.river_cell]):
            raise ValueError("Coordinate ordering differs")
        attempts = read_rk(work / "outer-rk.bin", len(r))
        settings = runtime.Settings(case.dt, case.river_dt)
        if eps != settings.epsilon or minimum != 0.1:
            raise ValueError("Different river step control constants")
        eq = (work / "outer-end.bin").read_bytes() == (root / (name + "-quiet") / "outer-end.bin").read_bytes()
        graph = case.graph
        if shared_conversion:
            if np.any(case.forcing.rain):
                raise ValueError("Expected the dry forcing used in the U diagnostic")
            graph = SharedConversionGraph(*graph._replace(area=area, river_area=area * ratio), ratio)
        state = runtime.initial_state(graph, case.initial)
        hot = int(np.flatnonzero(np.all(r == (2, 2), axis=1))[0])
        reports = []
        arrays = {}
        next_volume = None
        end_depth = None
        for step, ref in enumerate(originals):
            args = (state, jnp.int32(step), graph, case.params, case.forcing, case.gauge_river, settings)
            (last, obs, q), recorded, trace, count = observe(*args, hot)
            ordinary = runtime.snapshot_step(*args)
            effects = [differences(a, b) for a, b in zip(jax.tree.leaves((last, obs, q)), jax.tree.leaves(ordinary),
                                                        strict=True) if np.asarray(a).size]
            if bool(last.step_limit_hit):
                raise ValueError("JAX did not finish the coupled step")
            recorded.update(end_slope=last.hs, end_depth=last.hr, out=last.out)
            incoming_volume = next_volume
            next_volume = volume_from_depth(last.hr, graph)
            if step == 0:
                recorded["start_depth"] = case.initial.river
            f_rows = [a for a in attempts if a[0] == step + 1]
            f_control = np.array([[t, dt, err, reject, next_dt, next_time, raw[0, 0, hot],
                                    total[hot] / (6 * dt)]
                                   for _, t, dt, err, reject, next_dt, next_time, raw, _, total in f_rows])
            j_trace = np.asarray(trace)[:int(count)]
            branch_agreement = np.array_equal(f_control[:, 3], j_trace[:, 2])
            stage_inputs = np.stack([row[7][:, 1, :] for row in f_rows])
            stage_flows = np.stack([row[7][:, 0, :] for row in f_rows])
            transfer = ref["transfer"] * case.dt
            observed_diffs = {
                key: differences(recorded[key], value, r if key in RIVER_FIELDS else s if key in SLOPE_FIELDS else None)
                for key, value in ref.items()}
            fortran_floor = (f_control[:, 1] == minimum) & (f_control[:, 3] == 0)
            jax_floor = (j_trace[:, 1] == minimum) & (j_trace[:, 2] == 0)
            retraced_volume = ref["routed_depth"] * area * ratio
            carried_after_transfer = ref["routed_volume"] + transfer * area
            depth_after_reconversion = (retraced_volume + transfer * area) / (area * ratio)
            report = {
                "step": step + 1, "observations": observed_diffs,
                "first_numerically_different_observation": next(
                    (key for key, diff in observed_diffs.items() if diff["different_values"]), None),
                "jax_observation_effect_bitwise_equal": all(item["different_bits"] == 0 for item in effects),
                "jax_observation_effect_max_abs": max(item["max_abs"] for item in effects),
                "transfer_fortran_nonzero": int(np.count_nonzero(transfer)),
                "transfer_jax_nonzero": int(np.count_nonzero(recorded["transfer"])),
                "fortran_attempts": len(f_rows), "jax_attempts": int(count),
                "rejection_decisions_equal": branch_agreement,
                "fortran_floor_attempts": int(np.count_nonzero(f_control[:, 1] == minimum)),
                "jax_floor_attempts": int(np.count_nonzero(j_trace[:, 1] == minimum)),
                "fortran_floor_accepts_over_tolerance": int(np.count_nonzero(fortran_floor & (f_control[:, 2] > 1))),
                "jax_floor_accepts_over_tolerance": int(np.count_nonzero(jax_floor & (j_trace[:, 3] > 1))),
                "fortran_below_floor_attempts": int(np.count_nonzero(f_control[:, 1] < minimum)),
                "jax_below_floor_attempts": int(np.count_nonzero(j_trace[:, 1] < minimum)),
                "fortran_unclipped_volume_signs": {key: int(np.count_nonzero(test(stage_inputs, 0)))
                                                    for key, test in (("negative", np.less), ("zero", np.equal),
                                                                      ("positive", np.greater))},
                "routed_volume_from_fortran_depth": differences(retraced_volume, ref["routed_volume"], r),
                "shared_inputs_entry_volume": {
                    "one_area_factor": differences(ref["start_depth"] * (area * ratio), ref["start_volume"], r),
                    "cell_area_then_ratio": differences(ref["start_depth"] * area * ratio, ref["start_volume"], r),
                },
                "end_volume_from_fortran_depth_vs_jax_next_volume": differences(ref["end_depth"] * area * ratio, next_volume, r),
                "fortran_reconverted_depth_vs_next_entry": (
                    differences(ref["end_depth"] * area * ratio, originals[step + 1]["start_volume"], r)
                    if step + 1 < len(originals) else None),
            }
            if name == "exchange":
                # Feed the same routed state, effective transfer and geometry to both
                # arrangements. A net transfer can also include redistribution.
                report["shared_inputs_exchange_depth"] = {
                    "with_depth_to_volume": differences(depth_after_reconversion, ref["exchange_depth"], r),
                    "with_carried_volume": differences(carried_after_transfer / (area * ratio), ref["exchange_depth"], r),
                }
            if np.any(fortran_floor):
                i = int(np.flatnonzero(fortran_floor)[0])
                report["fortran_first_exact_floor_hotspot"] = {
                    "attempt_1based": i + 1, "error_ratio": float(f_control[i, 2]),
                    "used_flow": float(f_control[i, 7]), "stage_mean": float(np.mean(stage_flows[i, :, hot])),
                }
            if np.any(jax_floor):
                i = int(np.flatnonzero(jax_floor)[0])
                report["jax_first_exact_floor_hotspot"] = {
                    "attempt_1based": i + 1, "error_ratio": float(j_trace[i, 3]),
                    "used_flow": float(j_trace[i, 11]), "endpoint_flow": float(j_trace[i, 10]),
                    "stage_mean": float(np.mean(j_trace[i, 4:10])),
                }
            if branch_agreement:
                accepted = f_control[:, 3] == 0
                report["accepted_hotspot_flow"] = differences(j_trace[accepted, 11], f_control[accepted, 7])
                report["attempted_dt"] = differences(j_trace[:, 1], f_control[:, 1])
                report["elapsed_s"] = differences(j_trace[:, 0], f_control[:, 0] - step * case.dt)
            fortran_count = report["transfer_fortran_nonzero"]
            checks = {
                "fortran_recording_preserves_end_state": eq,
                "jax_recording_preserves_normal_step": report["jax_observation_effect_bitwise_equal"],
                "river_attempt_acceptance": bool(branch_agreement),
                "nonzero_transfer_cells": fortran_count == report["transfer_jax_nonzero"],
                "reference_transfer_matches_fixture": (fortran_count == 0 if name == "blocked" else fortran_count > 0),
            }
            if step:
                checks.update({
                    "river_depth_carried_bitwise": np.asarray(recorded["start_depth"]).tobytes() == end_depth.tobytes(),
                    "next_entry_converts_carried_depth_bitwise":
                        differences(recorded["start_volume"], incoming_volume)["different_bits"] == 0,
                })
            if shared_conversion:
                fortran_control = np.column_stack((f_control[:, 0] - step * case.dt, f_control[:, 1], f_control[:, 3]))
                checks.update(
                    fortran_rk_time_dt_acceptance_equal=bool(np.array_equal(j_trace[:, :3], fortran_control)),
                    fortran_river_entry_volume_bitwise=observed_diffs["start_volume"]["different_bits"] == 0,
                    fortran_terminal_river_depth_bitwise=observed_diffs["end_depth"]["different_bits"] == 0,
                    fortran_cumulative_outflow_bitwise=observed_diffs["out"]["different_bits"] == 0,
                )
                if step + 1 < len(originals):
                    report["next_entry_from_carried_depth"] = differences(next_volume, originals[step + 1]["start_volume"], r)
                    checks["fortran_next_entry_from_carried_depth_bitwise"] = (
                        report["next_entry_from_carried_depth"]["different_bits"] == 0
                    )
            end_depth = np.asarray(ordinary[0].hr)
            report["checks"] = checks
            failures.extend(f"{name} step {step + 1}: {key}" for key, passed in checks.items() if not passed)
            reports.append(report)
            arrays.update({f"step{step + 1}_fortran_{key}": value for key, value in ref.items()})
            arrays.update({f"step{step + 1}_jax_{key}": np.asarray(value) for key, value in recorded.items()})
            arrays.update({f"step{step + 1}_fortran_control": f_control, f"step{step + 1}_jax_control": j_trace,
                           f"step{step + 1}_fortran_raw_stage_volume_m3": stage_inputs,
                           f"step{step + 1}_fortran_stage_flow_m3s": stage_flows,
                           f"step{step + 1}_jax_next_volume_m3": np.asarray(next_volume)})
            state = ordinary[0]
        destination = output / name
        destination.mkdir(exist_ok=True)
        np.savez_compressed(destination / "comparison-arrays.npz", coordinates=r, slope_coordinates=s, area=area,
                            area_ratio=ratio, jax_storage_area=river_storage_area(graph), **arrays)
        all_trials[name] = {
            "fortran_observation_effect_bitwise_equal": eq,
            "storage_area_m2": differences(river_storage_area(graph), area * ratio, r),
            "hotspot_1based": r[hot].tolist(), "steps": reports,
        }
    return {"failures": failures, "fixtures": all_trials}


def outer_controls(rows):
    return [dict(time=time, dt=dt, ratio=ratio, rejected=bool(reject), next_dt=next_dt, next_time=next_time,
                 stages=stages, volume=end, flow=six / (6 * dt))
            for _, time, dt, ratio, reject, next_dt, next_time, stages, end, six in rows]


def reference_entries(initial, attempts):
    """A rejected trial consumes no volume, including across repeated retries."""
    entry = initial
    for attempt in attempts:
        yield entry
        if not attempt["rejected"]:
            entry = attempt["volume"]


def check_reference_trials(gates, initial, attempts, graph, params, coords, area, epsilon, minimum):
    """Replay the reference history independently of the adaptive JAX trajectory."""
    entries = reference_entries(initial, attempts)
    for i, (entry, attempt) in enumerate(zip(entries, attempts, strict=True), start=1):
        label = f"G_trial_start_{i:02d}"
        stages, updated, _, _, ratio, flow, _ = checked_probe(
            gates, f"{label}_observer_unchanged", entry, attempt["dt"], graph, params, epsilon, minimum,
        )
        raw = attempt["stages"]
        volumes = np.vstack((entry, np.maximum(raw[:-1, 1], 0)))
        gates.compare(f"{label}_stage_volume", stages[:, 0], volumes, "volume", coords=coords, area=area)
        gates.compare(f"{label}_stage_depth", stages[:, 1], volumes / area, "depth", coords=coords)
        gates.compare(f"{label}_stage_flow", stages[:, 3], raw[:, 0], "flow", coords=coords)
        gates.compare(f"{label}_updated_volume", updated, attempt["volume"], "volume", coords=coords, area=area)
        gates.compare(f"{label}_ratio", ratio, attempt["ratio"], "ratio")
        gates.compare(f"{label}_flow_selected", flow, attempt["flow"], "flow", coords=coords)


def check_g(root, gates):
    work = root / "minimum"
    case = load_case(work)
    r, s, area, ratio, epsilon, minimum, phases = read_state(work / "outer-state.bin")
    reference = phases[0]
    graph = case.graph
    settings = solver.Settings(case.dt, case.river_dt)
    indices = np.column_stack(np.nonzero(case.slope_index >= 0)) + 1
    gates.equal("G_slope_coordinates", indices, s)
    gates.equal("G_river_coordinates", indices[graph.river_cell], r)
    gates.equal("G_settings", (epsilon, minimum, case.dt), (settings.epsilon, .1, 1))
    gates.require("G_isolated_routing", not np.any(case.forcing.rain) and not np.any(case.params.ksv))
    gates.require("G_fortran_observer_unchanged",
                  (work / "outer-end.bin").read_bytes() == (root / "minimum-quiet/outer-end.bin").read_bytes())
    gates.arrays["G_river_coordinates"], gates.arrays["G_slope_coordinates"] = r, s
    base = solver.initial_state(graph, case.initial)
    hot = int(np.flatnonzero(np.all(r == (2, 2), axis=1))[0])
    args = (base, jnp.int32(0), graph, case.params, case.forcing, case.gauge_river, settings)
    captured = {True: [], False: []}
    observe = record_jax(Path(solver.__file__), trial_log=captured)
    result, phases, trace, count = observe(*args, hot)
    jax.effects_barrier()
    quiet = solver.snapshot_step(*args)
    gates.require("G_jax_observer_unchanged", bitwise_tree(result, quiet))
    gates.require("G_finished", not bool(result[0].step_limit_hit))
    ref = outer_controls(row for row in read_rk(work / "outer-rk.bin", len(r)) if row[0] == 1)
    got = captured[True]
    f_dt = np.array([row["dt"] for row in ref])
    accepted = ~np.array([row["rejected"] for row in ref])
    gates.equal("G_reference_attempt_reject_floor_remainder",
                (len(ref), sum(~accepted), sum(accepted & (f_dt == .1)), sum(accepted & (f_dt < .1))),
                (15, 4, 10, 1))
    gates.equal("G_jax_trial_count", (len(got), int(count)), (15, 15))
    storage_area = area * ratio
    check_reference_trials(gates, reference["start_volume"], ref, graph, case.params, r, storage_area, epsilon, minimum)
    river_trials(gates, "G", got, ref, 0, .1)
    gates.require("G_terminal_time", bool(got) and got[-1]["next_time"] == case.dt)
    gates.observations["G_geometry"] = {
        "cell_area_difference_m2": float(graph.area - area),
        "storage_area_difference_m2": (river_storage_area(graph) - storage_area).tolist(),
    }
    gates.compare("G_entry_depth", base.hr, reference["start_depth"], "depth", coords=r)
    gates.compare("G_entry_volume", phases["start_volume"], reference["start_volume"], "volume", coords=r, area=storage_area)
    f_entry = reference["start_volume"]
    for i, (j, f) in enumerate(zip(got, ref), start=1):
        stages = checked_probe(
            gates, f"G_attempt_{i:02d}_observer_unchanged", j["volume"], j["dt"], graph, case.params, settings.epsilon, .1,
        )[0]
        raw = f["stages"]
        f_volume = np.vstack((f_entry, np.maximum(raw[:-1, 1], 0)))
        gates.compare(f"G_attempt_{i:02d}_stage_volume", stages[:, 0], f_volume, "volume", coords=r, area=storage_area)
        gates.compare(f"G_attempt_{i:02d}_stage_depth", stages[:, 1], f_volume / storage_area, "depth", coords=r)
        gates.compare(f"G_attempt_{i:02d}_stage_flow", stages[:, 3], raw[:, 0], "flow", coords=r)
        gates.compare(f"G_attempt_{i:02d}_updated_volume", j["updated_volume"], f["volume"],
                      "volume", coords=r, area=storage_area)
        gates.compare(f"G_attempt_{i:02d}_flow_selected", j["flow"], f["flow"], "flow", coords=r)
        gates.arrays[f"G_attempt_{i:02d}_fortran_unclipped_pre_update_m3"] = raw[:, 1]
        if not f["rejected"]:
            f_entry = f["volume"]
    first = ref[0]
    clipped = np.asarray(probe_clamps(reference["start_volume"], first["dt"], graph, case.params)[0])
    negative = first["stages"][:, 1] < 0
    gates.require("G_same_entry_first_negative_was_exercised", bool(np.any(negative)))
    gates.equal("G_same_entry_first_negative_clipped_to_zero", clipped[negative], np.zeros(np.count_nonzero(negative)))
    gates.arrays["G_same_entry_first_negative_indices_1based"] = np.argwhere(negative) + 1
    gates.compare("G_routed_volume", phases["routed_volume"], reference["routed_volume"], "volume", coords=r, area=storage_area)
    gates.compare("G_routed_depth", phases["routed_depth"], reference["routed_depth"], "depth", coords=r)
    gates.compare("G_terminal_depth", result[0].hr, reference["end_depth"], "depth", coords=r)
    gates.compare("G_terminal_slope", result[0].hs, reference["end_slope"], "depth", coords=s)
    gates.compare("G_interval_flow", result[2], reference["discharge"], "flow", coords=r)
    gates.arrays["G_hotspot_trace"] = np.asarray(trace)[:int(count)]
