"""Compare coupled phases, bounded controls, and a quiet slope window."""
from decimal import Decimal, InvalidOperation
from pathlib import Path
import re
import struct

import numpy as np

from rri.casefiles import Control, load_grid, rain_frames, sha256_file as digest

from .coupling_exchange import observed_exchange
from .coupling_support import read
from .outer_comparison import RIVER_FIELDS, SLOPE_FIELDS, read_rk, read_state

STEPS = 2
DT = 20
RAIN_BOUNDARY = 15


def native(root):
    work = root / "record"
    r, s, area, ratio, eps, minimum, steps = read_state(work / "outer-state.bin", STEPS)
    nr, ns = len(r), len(s)
    with (work / "basin-geometry.bin").open("rb") as stream:
        down = read(stream, nr, "<i4") - 1
        r_out = read(stream, nr, "<i4") == 2
        s_out = read(stream, ns, "<i4") == 2
        geometry = read(stream, 6 * nr).reshape(6, nr)
        if stream.read(1):
            raise ValueError("Unexpected coupled geometry bytes")
    soil = np.fromfile(work / "basin-soil.bin", dtype="<f8").reshape(STEPS, 1 + 2 * ns)
    entry = np.fromfile(work / "basin-start.bin", dtype="<f8").reshape(2 + ns)
    branches = np.fromfile(work / "basin-exchange.bin", dtype="<i4").reshape(STEPS, nr, 5)
    if not np.all(branches[:, :, 0] == np.arange(1, nr + 1)):
        raise ValueError("Unexpected coupled exchange cell ordering")
    branches = branches[:, :, 1:].copy()
    branches[:, :, 3] = branches[:, :, 3] > 0
    river = read_rk(work / "outer-rk.bin", nr)
    return r, s, area, ratio, eps, minimum, steps, down, r_out, s_out, geometry, soil, entry, branches, river


def physical_branches(steps, r_out, s_out, soil, entry, branches):
    return {
        "internal_levee_exchange": any(np.any(np.isin(labels[:, 0], (3, 4)) & ~r_out & (row["transfer"] != 0))
                                       for row, labels in zip(steps, branches, strict=True)),
        "positive_infiltration": bool(np.any(np.diff(np.vstack((entry[2:], soil)), axis=0) > 0)),
        "positive_slope_outlet": any(np.any(row["infiltration_slope"][s_out] > 0) for row in steps),
        "positive_river_outlet": any(np.any(row["exchange_depth"][r_out] > 0) for row in steps),
        "outlets_reset": all(not (np.any(row["end_slope"][s_out]) or np.any(row["end_depth"][r_out])) for row in steps),
    }


def branches_occur(steps, r_out, s_out, slope, rejected, soil, entry, branches):
    return {
        "rain_retry_crosses_boundary": bool(
            len(slope) > 1 and slope["step"][0] == slope["step"][1] == 1 and rejected[0]
            and slope["time"][0] == slope["time"][1] and slope["frame"][0] == slope["frame"][1]
            and slope["time"][1] + slope["dt"][1] <= RAIN_BOUNDARY < slope["time"][0] + slope["dt"][0]
        ),
        "advances_to_another_rain_frame": bool(np.any(slope["frame"] != slope["frame"][0])),
        **physical_branches(steps, r_out, s_out, soil, entry, branches),
    }


def phase_endpoint(phase, infiltration, time):
    return np.r_[time, phase["out"], phase["end_depth"], phase["end_slope"], infiltration, phase["discharge"]]


def low_endpoints(root, gates, steps, soil, ns):
    endpoints = [np.fromfile(root / name / "outer-end.bin", dtype="<f8")
                 for name in ("quiet-prefix", "quiet")]
    for i, quiet in enumerate(endpoints):
        measured = phase_endpoint(steps[i], soil[i, 1:1 + ns], (i + 1) * DT)
        gates.arrays[f"low_step_{i + 1}_from_phase_terminal"] = measured
        gates.arrays[f"low_step_{i + 1}_independent_quiet_terminal"] = quiet
        gates.require(f"low_step_{i + 1}_phase_terminal_matches_quiet", measured.tobytes() == quiet.tobytes())
    recorded_end = np.fromfile(root / "record/outer-end.bin", dtype="<f8")
    return recorded_end, endpoints[-1]


def observe_rain_table(path, inputs, gates, label):
    control = Control(inputs)
    header, dem = load_grid(control.file(4))
    expected = list(rain_frames(control.file(3)))
    times = np.array([t for t, _ in expected])
    rainfall = np.stack([f for _, f in expected])
    out_rows, out_cols = dem.shape
    _, rows, cols = rainfall.shape
    dx, dy = control.values(16)
    cell = header["cellsize"]
    row_index = rows - np.trunc((header["yllcorner"] + (out_rows - np.arange(out_rows) - .5) * cell
                                 - control.scalar(15)) / dy).astype(int)
    col_index = 1 + np.trunc((header["xllcorner"] + (np.arange(out_cols) + .5) * cell - control.scalar(14)) / dx).astype(int)
    y, x = np.nonzero(dem > -100)
    coords = np.column_stack((y + 1, x + 1))
    with path.open("rb") as stream:
        dimensions = read(stream, 5, "<i4")
        frame_count, nr, nc, ny, nx = dimensions
        direct_times = read(stream, frame_count + 1, "<i4")
        direct_y, direct_x = read(stream, ny, "<i4"), read(stream, nx, "<i4")
        values = read(stream, (frame_count + 1) * nr * nc).reshape((frame_count + 1, nr, nc), order="F")
        if stream.read(1):
            raise ValueError("Unexpected rain table bytes")
    gates.equal(f"{label}_dimensions", dimensions, (len(times) - 1, rows, cols, out_rows, out_cols))
    gates.equal(f"{label}_timestamps", direct_times, times)
    gates.equal(f"{label}_row_mapping", direct_y, row_index)
    gates.equal(f"{label}_column_mapping", direct_x, col_index)
    gates.compare(f"{label}_mmh_to_mps", values, rainfall * (1.0 / 3_600_000.0), "rain_rate")
    cy, cx = direct_y[y] - 1, direct_x[x] - 1
    mapped = np.zeros((len(direct_times), len(coords)))
    valid = (cy >= 0) & (cy < nr) & (cx >= 0) & (cx < nc)
    mapped[:, valid] = values[:, cy[valid], cx[valid]]
    return coords, mapped, {
        "direct_table_sha256": digest(path), "dry_unmapped_cells_1based": coords[~valid].tolist(),
        "raw_grid_values_mps": values.tolist(), "derived_sample_model": "frame lookup plus fixed cell map",
    }


def first_slope_window(root, gates, nr, ns, expected_coords, inputs):
    work = root / "first-window"
    gates.require("first_window_frozen_input", all(digest(work / name) == sha for name, sha in inputs.items()))
    expected_boundary = first_step_phases(root / "record", nr, ns)
    expected_boundary["outer-end.bin"] = (root / "quiet-prefix/outer-end.bin").read_bytes()
    for name, expected in expected_boundary.items():
        gates.require(f"first_window_common_{name}", (work / name).read_bytes() == expected)
    coords, mapped, witness = observe_rain_table(work / "native-rain-table.bin", work, gates, "first_window_rain")
    gates.equal("first_window_rain_coordinates", coords, expected_coords)
    columns = [("step", "<i4"), ("time", "<f8"), ("dt", "<f8"), ("frame", "<i4"), ("ratio", "<f8")]
    direct = np.fromfile(work / "basin-slope.bin", dtype=columns)
    after = np.fromfile(work / "slope-next.bin", dtype=[("reject", "<i4"), ("next_dt", "<f8"), ("next_time", "<f8")])
    if ((work / "basin-slope.bin").stat().st_size != direct.nbytes
            or (work / "slope-next.bin").stat().st_size != after.nbytes
            or not len(direct) or len(direct) != len(after) or not np.all(direct["step"] == 1)):
        raise ValueError("Missing or out-of-window Fortran slope trials")
    gates.equal("first_window_trial_and_advancement_count",
                (len(direct), len(after)), (25, 25))
    combined = np.empty(len(direct), dtype=[*columns, ("rain", "<f8", ns)])
    for name in direct.dtype.names:
        combined[name] = direct[name]
    combined["rain"] = mapped[direct["frame"]]
    gates.observations["first_window_capture"] = {
        "direct_control_count": len(direct),
        "direct_fields": [*direct.dtype.names, *after.dtype.names],
        "derived_rainfall": witness,
    }
    return combined, after


def first_step_phases(work, nr, ns):
    """Byte slices for the recorded first external step, including common static records."""
    state_header = 2 * 4 + 3 * 8 + 2 * (nr + ns) * 4 + nr * 8
    state_row = 4 + (8 * nr + 5 * ns + 1) * 8
    widths = {"outer-state.bin": state_header + state_row, "basin-soil.bin": (1 + 2 * ns) * 8,
              "basin-exchange.bin": nr * 5 * 4, "budget.bin": 7 * 8}
    result = {name: (work / name).read_bytes()[:width] for name, width in widths.items()}
    result.update({name: (work / name).read_bytes() for name in ("basin-start.bin", "basin-geometry.bin")})
    for name, width in (("outer-rk.bin", 2 * 4 + (5 + 14 * nr) * 8), ("drain.bin", 4 * 4 + 8)):
        data = (work / name).read_bytes()
        if len(data) % width:
            raise ValueError(f"Unexpected {name} extent")
        result[name] = b"".join(data[i:i + width] for i in range(0, len(data), width)
                                if struct.unpack_from("<i", data, i)[0] == 1)
    return result


def compare_coupled(root, gates, meta):
    import jax
    import jax.numpy as jnp

    from rri import solver
    from rri.domain import load_case

    from .hydraulic import bitwise_tree, outer_controls, river_trials
    from .outer_comparison import record_jax

    inputs = meta["fixture_inputs"]
    gates.require("coupled_frozen_fortran_reference",
                  all(digest(root / mode / name) == sha for name, sha in inputs.items()
                      for mode in ("input", "record", "quiet-prefix", "quiet", "first-window")))
    case = load_case(root / "input")
    graph = case.graph
    r, s, area, ratio, eps, minimum, steps, down, r_out, s_out, geometry, soil, entry, branches, river = native(root)
    ends = low_endpoints(root, gates, steps, soil, len(s))
    slope, f_control = first_slope_window(root, gates, len(r), len(s), s, inputs)
    native_checks = branches_occur(steps, r_out, s_out, slope, f_control["reject"],
                                   soil[:, 1:1 + len(s)], entry, branches)
    for label, passed in native_checks.items():
        gates.require(f"coupled_fortran_required_{label}", passed)
    gates.require("coupled_fortran_observer_unchanged", ends[0].tobytes() == ends[1].tobytes())
    quiet_window = quiet_slope_window(root / "quiet", ends[1], s, gates)
    gates.observations["reference_scope"] = (
        "low-observation physical phases, qualified direct first-step slope controls, "
        "and second-step quiet stdout, terminal and rule-derived controls"
    )
    end_slope = slice(2 + len(r), 2 + len(r) + len(s))
    gates.arrays["coupled_fortran_terminal_record"], gates.arrays["coupled_fortran_terminal_quiet"] = ends
    gates.observations["coupled_fortran_observer_slope_diff"] = {
        "changed_cells_1based": s[ends[0][end_slope] != ends[1][end_slope]].tolist(),
        "max_abs_m": float(np.max(np.abs(ends[0][end_slope] - ends[1][end_slope]))),
    }
    budgets = np.fromfile(root / "record/budget.bin", dtype="<f8").reshape(STEPS, len(solver.STORAGE_FIELDS))
    drains = np.fromfile(root / "record/drain.bin", dtype=[
        ("step", "<i4"), ("row", "<i4"), ("col", "<i4"), ("kind", "<i4"), ("volume", "<f8"),
    ])
    bounds = np.column_stack(np.nonzero(case.slope_index >= 0)) + 1
    settings = solver.Settings(case.dt, case.river_dt)
    for label, got, expected in (
        ("duration", (case.dt, DT * STEPS, eps, minimum), (DT, meta["duration_seconds"], settings.epsilon, .1)),
        ("slope_coords", bounds, s), ("river_coords", bounds[graph.river_cell], r),
        ("slope_outlets", graph.slope_outlet, s_out), ("river_outlets", graph.river_outlet, r_out),
        ("downstream", graph.river.target, down[graph.river.source]),
        ("design_outlet", s[s_out], [(5, 5)]), ("design_river_outlet", r[r_out], [(5, 5)]),
    ):
        gates.equal(f"coupled_{label}", got, expected)
    gates.require("coupled_rain_frame_at_15s", RAIN_BOUNDARY in case.forcing.times)
    gates.arrays["coupled_river_coordinates"], gates.arrays["coupled_slope_coordinates"] = r, s
    gates.observations["coupled_fortran_branches"] = native_checks
    gates.observations["coupled_geometry_differences"] = {
        "cell_area_m2": float(graph.area - area),
        "river_storage_area_m2": (solver.river_storage_area(graph) - area * ratio).tolist(),
        "width_m": (graph.river.width - geometry[4][graph.river.source]).tolist(),
    }
    forcing, slope_log = [], []
    trial_log = {True: [], False: []}
    observe = record_jax(Path(solver.__file__), forcing_log=forcing, slope_log=slope_log, trial_log=trial_log,
                         trial_location=True)
    classify = observed_exchange()
    state = solver.initial_state(graph, case.initial)
    volume_from_depth = jax.jit(solver.river_volume)
    hot = int(np.flatnonzero(np.all(r == (2, 2), axis=1))[0])
    rain_hot = int(np.flatnonzero(np.all(s == (2, 3), axis=1))[0])
    j_steps, j_soil, j_branches, j_slope, j_reject = [], [], [], [], []
    j_initial = np.r_[state.rain, state.out, state.infiltrated]
    gates.compare("coupled_initial_infiltrated", state.infiltrated, entry[2:], "depth", coords=s)
    f_previous = np.r_[entry[:2], np.zeros(len(solver.STORAGE_FIELDS) - 2)]
    j_previous = np.r_[state.rain, state.out, np.zeros(len(solver.STORAGE_FIELDS) - 2)]
    f_soil_previous, j_soil_previous = entry[2:], np.asarray(state.infiltrated)
    carried = None
    representative = []
    for i, f_step in enumerate(steps):
        label = f"coupled_step_{i + 1}"
        t0 = i * case.dt
        forcing.clear()
        slope_log.clear()
        for series in trial_log.values():
            series.clear()
        args = (state, jnp.int32(i), graph, case.params, case.forcing, case.gauge_river, settings)
        result, fields, _, n = observe(*args, hot)
        jax.effects_barrier()
        ordinary = solver.snapshot_step(*args)
        last, observed, flow = result
        gates.require(f"{label}_jax_observer_unchanged", bitwise_tree(result, ordinary))
        gates.require(f"{label}_finished", not bool(last.step_limit_hit))

        got_river = trial_log[True]
        f_river = outer_controls(row for row in river if row[0] == i + 1)
        gates.equal(f"{label}_river_trial_count", (len(got_river), int(n)), (len(f_river), len(f_river)))
        river_trials(gates, f"{label}_river", got_river, f_river, t0, minimum)
        gates.require(f"{label}_river_completed_time", bool(got_river) and got_river[-1]["next_time"] == t0 + case.dt)
        got_slope = trial_log[False]
        frames = np.array([fr for fr, _ in forcing], dtype=int)
        if i == 0:
            selection = slope["step"] == i + 1
            native_slope = slope[selection]
            gates.equal(f"{label}_slope_trial_count", (len(got_slope), len(forcing)), (len(native_slope), len(native_slope)))
            f_slope = [
                {"time": a["time"], "dt": a["dt"], "ratio": a["ratio"], "rejected": bool(b["reject"]),
                 "next_dt": b["next_dt"], "next_time": b["next_time"]}
                for a, b in zip(native_slope, f_control[selection], strict=True)
            ]
            river_trials(gates, f"{label}_slope", got_slope, f_slope, t0, 1.0)
            gates.require(f"{label}_slope_completed_time", bool(got_slope) and got_slope[-1]["next_time"] == t0 + case.dt)
            gates.equal(f"{label}_rain_frame", frames, native_slope["frame"])
            rains = np.stack([rain for _, rain in forcing])
            gates.compare(f"{label}_applied_rain_rate", rains, native_slope["rain"], "rain_rate", coords=s)
        else:
            compare_quiet_slope(gates, f"{label}_quiet", got_slope, frames, t0, quiet_window)
        j_slope.extend((i + 1, trial["time"], trial["dt"], frame) for trial, frame in zip(got_slope, frames, strict=True))
        j_reject.extend(bool(trial["reject"]) for trial in got_slope)

        fields.update(end_depth=last.hr, end_slope=last.hs, out=jnp.atleast_1d(last.out))
        transfer = np.asarray(fields["transfer"])
        ref = dict(f_step, transfer=f_step["transfer"] * case.dt)
        for name, expected in ref.items():
            coords = r if name in RIVER_FIELDS else s if name in SLOPE_FIELDS else None
            if name in ("start_volume", "routed_volume"):
                kind = "volume"
            elif name == "discharge":
                kind = "flow"
            elif name == "out":
                kind = "total"
            else:
                kind = "depth"
            gates.compare(f"{label}_{name}", fields[name], expected, kind, coords=coords,
                          area=area * ratio if kind == "volume" else None)
        if carried is not None:
            gates.require(f"{label}_carried_depth_uses_normal_conversion", bitwise_tree(fields["start_volume"], carried))
        carried = volume_from_depth(ordinary[0].hr, graph)
        flags = classify(fields["routed_slope"][graph.river_cell], fields["routed_depth"], graph.bank_depth, graph.levee,
                         solver.river_area_ratio(graph), 2 * settings.dt * graph.reach_length / graph.area)
        j_flags = np.column_stack(list(map(np.asarray, flags[1:])))
        gates.equal(f"{label}_exchange_branches", j_flags, branches[i])
        gates.equal(f"{label}_exchange_direction", np.sign(transfer), np.sign(ref["transfer"]), coords=r)
        j_steps.append(fields)
        j_branches.append(j_flags)

        f_infiltration = soil[i, 1:1 + len(s)]
        j_infiltration = np.asarray(last.infiltrated)
        f_increment, j_increment = f_infiltration - f_soil_previous, j_infiltration - j_soil_previous
        gates.compare(f"{label}_cumulative_infiltration", j_infiltration, f_infiltration, "depth", coords=s)
        gates.compare(f"{label}_infiltration_increment", j_increment, f_increment, "depth", coords=s)
        gates.equal(f"{label}_infiltration_active", j_increment > 0, f_increment > 0, coords=s)
        f_soil_previous, j_soil_previous = f_infiltration, j_infiltration
        j_soil.append(j_infiltration)
        for kind, phase, mask, scale, coords in (
            (1, "infiltration_slope", s_out, np.full(len(s), area), s),
            (2, "exchange_depth", r_out, area * ratio, r),
        ):
            f_drain = drains[(drains["step"] == i + 1) & (drains["kind"] == kind)]
            loc = coords[mask]
            gates.equal(f"{label}_drain_{kind}_coords", loc, np.column_stack((f_drain["row"], f_drain["col"])))
            if kind == 1:
                j_drain = np.asarray(fields[phase])[mask] * graph.area
            else:
                j_drain = np.asarray(volume_from_depth(fields[phase], graph))[mask]
            gates.compare(f"{label}_drain_{kind}_volume", j_drain, f_drain["volume"], "volume",
                          area=scale[mask], coords=loc)
            gates.equal(f"{label}_drain_{kind}_positive", j_drain > 0, f_drain["volume"] > 0, coords=loc)
        gates.equal(f"{label}_slope_outlet_reset", np.asarray(last.hs)[s_out], np.zeros(np.count_nonzero(s_out)))
        gates.equal(f"{label}_river_outlet_reset", np.asarray(last.hr)[r_out], np.zeros(np.count_nonzero(r_out)))
        j_budget, f_budget = np.asarray(observed.storage), budgets[i]
        for col, name in enumerate(solver.STORAGE_FIELDS):
            gates.compare(f"{label}_budget_{name}", j_budget[col], f_budget[col], "balance" if name == "balance" else "total")
            if name in ("rain", "out"):
                gates.compare(f"{label}_increment_{name}", j_budget[col] - j_previous[col],
                              f_budget[col] - f_previous[col], "total")
        f_previous, j_previous = f_budget, j_budget
        representative.append({
            "step": i + 1, "river_cells": r.tolist(), "transfer_m_fortran": ref["transfer"].tolist(),
            "transfer_m_jax": transfer.tolist(), "infiltrating_slope_cells": s[j_increment > 0].tolist(),
            "slope_attempts": len(got_slope), "river_attempts": len(got_river),
            "slope_cell_2_3_depth_m": [float(np.asarray(fields["routed_slope"])[rain_hot]),
                                       float(ref["routed_slope"][rain_hot])],
        })
        state = ordinary[0]
    actual_slope = np.array(j_slope, dtype=[("step", "i4"), ("time", "f8"), ("dt", "f8"), ("frame", "i4")])
    actual = physical_branches(j_steps, r_out, s_out, np.stack(j_soil), j_initial, j_branches)
    gates.observations["jax_only_slope_branches"] = branches_occur(
        j_steps, r_out, s_out, actual_slope, j_reject, np.stack(j_soil), j_initial, j_branches)
    for label, passed in actual.items():
        gates.require(f"coupled_required_{label}", passed)
    gates.observations["coupled_representative_cells"] = representative


def quiet_slope_window(quiet, endpoint, coords, gates):
    control = Control(quiet)
    if (control.scalar(11) != 20 or control.scalar(10) != 1 or any((*control.values(57), *control.values(61)))
            or any(control.values(32))):
        raise ValueError("Quiet derivation requires the original 20-second case with disabled boundaries and groundwater")
    dt = int(control.scalar(11))
    duration = int(control.scalar(10) * 3600)

    path = quiet / "intel.log"
    lines = [(i, line.strip()) for i, line in enumerate(path.read_text().splitlines(), 1) if line.strip()]
    headers = [(i, int(step), int(total)) for i, line in lines
               if (match := re.fullmatch(r"(\d+)\s*/\s*(\d+)", line))
               for step, total in (match.groups(),)]
    total = duration // dt
    if [(step, count) for _, step, count in headers] != [(1, total), (2, total)]:
        raise ValueError("Quiet stdout must contain exactly the first two outer steps")
    header_line, _, _ = headers[-1]
    tail = [(i, line) for i, line in lines if i > header_line]
    if len(tail) != 1 or not (event := re.fullmatch(r"shrink \(slo\):\s+(\S+)\s+(\S+)\s+(\d+)", tail[0][1])):
        raise ValueError("Quiet stdout must contain exactly one slope shrink after entering step two")
    shrink_text, ratio_text, location_text = event.groups()
    try:
        shrink, ratio = (Decimal(value.upper().replace("D", "E")) for value in (shrink_text, ratio_text))
    except InvalidOperation as error:
        raise ValueError("Quiet slope shrink has an invalid decimal") from error
    location = int(location_text)
    if (not shrink.is_finite() or not ratio.is_finite() or not dt / 2 < shrink < dt - 1
            or ratio <= 1 or not 1 <= location <= len(coords)):
        raise ValueError("Quiet shrink cannot support the original one-retry and endpoint derivation")
    end = 2 * dt
    if not len(endpoint):
        raise ValueError("Quiet endpoint is empty")
    gates.require("quiet_step_two_measured_terminal", endpoint[0] == end)
    expected_shrink = max(Decimal("0.9") * dt / ratio.sqrt().sqrt(), Decimal(dt) / 2, Decimal(1))
    gates.compare("quiet_shrink_consistent_with_displayed_ratio", float(shrink), float(expected_shrink), "time")
    rain_times = [time for time, _ in rain_frames(control.file(3))]
    frames = [frame for frame, (left, right) in enumerate(zip(rain_times, rain_times[1:]), 1) if left < end <= right]
    if len(frames) != 1:
        raise ValueError("Quiet end must have an unambiguous original rainfall frame")
    frame, = frames
    remainder = Decimal(dt) - shrink
    expected = {
        "time": [0, 0, float(shrink)], "dt": [dt, float(shrink), float(remainder)],
        "next_dt": [float(shrink), float(shrink), float(remainder)], "next_time": [0, float(shrink), dt],
        "reject": [True, False, False], "frame": [frame] * 3,
    }
    gates.observations["second_window_quiet"] = {
        "stdout_header_line": header_line, "stdout_shrink_line": tail[0][0], "scope": "step 2 through end of stdout",
        "displayed_post_reject_dt_seconds": shrink_text, "displayed_rejected_error_ratio": ratio_text,
        "displayed_dt_last_place_seconds": str(Decimal(1).scaleb(shrink.as_tuple().exponent)),
        "displayed_ratio_last_place": str(Decimal(1).scaleb(ratio.as_tuple().exponent)),
        "displayed_maxloc_1based": location, "maxloc_cell_1based": coords[location - 1].tolist(),
        "measured_terminal_seconds": float(endpoint[0]), "derived_controls": expected,
        "derived_rain_frame_interval_seconds": rain_times[frame - 1:frame + 1],
        "accepted_fortran_ratios": "values and finiteness unobserved; if finite, at most one",
        "comparison": "displayed decimals and rule-derived values use the approved time and ratio limits",
    }
    return expected, float(ratio), location


def compare_quiet_slope(gates, label, got, frames, t0, window):
    expected, ratio, location = window
    gates.equal(f"{label}_trial_count", (len(got), len(frames)), (3, 3))
    for field in ("time", "dt", "next_dt", "next_time"):
        origin = t0 if field in ("time", "next_time") else 0
        gates.compare(f"{label}_{field}", [row[field] - origin for row in got], expected[field], "time")
    gates.equal(f"{label}_reject", [row["reject"] for row in got], expected["reject"])
    gates.equal(f"{label}_rain_frame", frames, expected["frame"])
    gates.compare(f"{label}_displayed_rejected_ratio", [row["ratio"] for row in got[:1]], [ratio], "ratio")
    gates.equal(f"{label}_displayed_rejected_maxloc", [row["maxloc"] for row in got[:1]], [location])
    gates.require(f"{label}_no_advance_on_reject", all(row["time"] == row["next_time"] for row in got if row["reject"]))
    gates.require(f"{label}_completed_time", bool(got) and got[-1]["next_time"] == t0 + expected["next_time"][-1])
