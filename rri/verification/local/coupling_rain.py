"""Rain selection and outlet drainage probes."""
from pathlib import Path
import shutil

import numpy as np

from rri.casefiles import Control, load_grid

from .coupling import RAIN_TRIALS
from .coupling_support import differences, instrument, read, replace_once

STEPS = 4

def observe_rain():
    from rri import solver

    source = Path(solver.__file__).read_text()
    forcing = []
    attempts = []
    outlets = []
    additions = (
        ("        rain = forcing.rain[idx]\n", "        jax.debug.callback(log_forcing, time, idx, rain, ordered=True)\n"),
        ("        reject = (scaled > 1) & ((dt > dt_min) | flux_control)\n",
         "        if not river:\n            jax.debug.callback(log_attempt, time, dt, scaled, reject, ordered=True)\n"),
    )
    for anchor, code in additions:
        source = replace_once(source, anchor, anchor + code)
    anchor = "    out = state.out + jnp.sum(jnp.where(graph.slope_outlet, hs, 0)) * graph.area\n"
    source = replace_once(source, anchor, "    jax.debug.callback(log_outlet, hs, vr, ordered=True)\n" + anchor)
    namespace = {"__name__": __name__, "log_forcing": lambda *args: forcing.append(tuple(map(np.asarray, args))),
                 "log_attempt": lambda *args: attempts.append(tuple(map(np.asarray, args))),
                 "log_outlet": lambda *args: outlets.append(tuple(map(np.asarray, args)))}
    exec(compile(source, "<rain observation>", "exec"), namespace)
    return namespace["snapshot_step"], forcing, attempts, outlets


def compare_rain(root, name, arrays_name, *, adjoint):
    import jax
    import jax.numpy as jnp
    from rri import solver
    from rri.domain import load_case

    work = root / name
    case = load_case(work)
    with (work / "rain-phase.bin").open("rb") as stream:
        nr, ns = read(stream, 2, "<i4")
        area, = read(stream, 1)
        ratio = read(stream, nr)
        slope_coords = read(stream, 2 * ns, "<i4").reshape(2, ns).T
        river_coords = read(stream, 2 * nr, "<i4").reshape(2, nr).T
        slope_outlet = read(stream, ns, "<i4") == 2
        river_outlet = read(stream, nr, "<i4") == 2
        stages = []
        for step in range(1, STEPS + 1):
            if read(stream, 1, "<i4").item() != step:
                raise ValueError("Invalid external step ordering")
            stages.append(tuple(read(stream, n) for n in (2, ns, nr, 1, ns, nr)))
        if stream.read(1):
            raise ValueError("Unexpected phase data")
    coords = np.column_stack(np.nonzero(case.slope_index >= 0)) + 1
    if not (np.array_equal(coords, slope_coords) and np.array_equal(coords[case.graph.river_cell], river_coords)
            and np.array_equal(case.graph.slope_outlet, slope_outlet) and np.array_equal(case.graph.river_outlet, river_outlet)):
        raise ValueError("Incompatible coordinates or outlet flags")
    trial_dtype = np.dtype([
        ("step", "<i4"), ("t", "<f8"), ("dt", "<f8"), ("frame", "<i4"), ("frame_t", "<i4"),
        ("error_ratio", "<f8"), ("rain", "<f8", ns)])
    trial_file = work / "rain-trial.bin"
    if trial_file.stat().st_size % trial_dtype.itemsize:
        raise ValueError(f"Truncated rain trial: {trial_file}")
    raw = np.fromfile(trial_file, dtype=trial_dtype)
    if set(raw["step"]) != set(range(1, STEPS + 1)):
        raise ValueError("Unexpected rain trial step numbers")
    observe, forcing, attempts, outlets = observe_rain()
    state = solver.initial_state(case.graph, case.initial)
    settings = solver.Settings(case.dt, case.river_dt, adjoint=adjoint, limit=128)
    report = []
    snapshots = {}
    for step, stage in enumerate(stages):
        forcing.clear()
        attempts.clear()
        outlets.clear()
        args = (state, jnp.int32(step), case.graph, case.params, case.forcing, case.gauge_river, settings)
        ordinary = solver.snapshot_step(*args)
        last, obs, flow = observe(*args)
        jax.effects_barrier()
        observer = all(np.asarray(a).tobytes() == np.asarray(b).tobytes() for a, b in
                       zip(jax.tree.leaves((last, obs, flow)), jax.tree.leaves(ordinary), strict=True))
        initial, hs, hr, out, end_hs, end_hr = stage
        accum_rain, begin_out = initial
        chosen, = outlets
        jhs, jvr = chosen
        rain_log = []
        original = raw[raw["step"] == step + 1]
        for a, b in zip(attempts, forcing, strict=True):
            t, dt, err, reject = a
            sample, index, rain = b
            rain_log.append((float(t), float(dt), float(sample), int(index), int(case.forcing.times[index]),
                             float(err), bool(reject), rain))
        fortran_rejected = (original["error_ratio"] > 1) & (original["dt"] > 1)

        def first_difference(reference, actual):
            mismatch = next((i for i, (a, b) in enumerate(zip(reference, actual), 1) if a != b), None)
            if mismatch is None and len(reference) != len(actual):
                return min(len(reference), len(actual)) + 1
            return mismatch

        first_rain_diff = first_difference(original["frame"], [j[3] for j in rain_log])
        first_acceptance_diff = first_difference(fortran_rejected, [j[6] for j in rain_log])
        first_frame = int(original[0]["frame"])
        boundary = int(case.forcing.times[first_frame - 1])
        crosses_on_retry = bool(
            len(original) > 1 and fortran_rejected[0]
            and original[0]["t"] == original[1]["t"] and original[0]["frame"] == original[1]["frame"]
            and original[1]["t"] + original[1]["dt"] <= boundary < original[0]["t"] + original[0]["dt"]
        )
        fortran_slope_out = float(np.sum(hs[slope_outlet]) * area)
        fortran_river_out = float(np.sum((hr * area * ratio)[river_outlet]))
        report.append({
            "step": step + 1, "first_different_frame_by_attempt": first_rain_diff,
            "first_different_acceptance_by_attempt": first_acceptance_diff,
            "fortran_retry_crosses_frame_boundary": crosses_on_retry,
            "fortran": [{"start": float(f["t"]), "dt": float(f["dt"]), "frame": int(f["frame"]), "frame_time": float(f["frame_t"]),
                         "error_ratio": float(f["error_ratio"]), "rejected": bool(f["error_ratio"] > 1 and f["dt"] > 1)}
                        for f in original],
            "jax": [dict(zip(("start", "dt", "sample_time", "frame", "frame_time", "error_ratio", "rejected"), j[:7], strict=True))
                    for j in rain_log],
            "max_paired_cell_rain_difference_mps": max(differences(j[7], f["rain"], slope_coords)["max_abs"]
                                                      for f, j in zip(original, rain_log)),
            "fortran_zero_rain_cells": int(np.count_nonzero(original[0]["rain"] == 0)),
            "fortran_slope_drained_m3": fortran_slope_out, "fortran_river_drained_m3": fortran_river_out,
            "fortran_outlet_increment_residual_m3": float(out[0] - begin_out - fortran_slope_out - fortran_river_out),
            "jax_slope_drained_m3": float(np.sum(jhs[slope_outlet]) * case.graph.area),
            "jax_river_drained_m3": float(np.sum(jvr[river_outlet])),
            "both_reset_outlets_to_zero": bool(not (np.any(end_hs[slope_outlet]) or np.any(end_hr[river_outlet])
                                                   or np.any(last.hs[slope_outlet]) or np.any(last.hr[river_outlet]))),
            "cumulative_rain_m3": differences([float(last.rain)], [accum_rain]),
            "cumulative_out_m3": differences([float(last.out)], out),
            "end_slope_m": differences(last.hs, end_hs, slope_coords),
            "end_river_m": differences(last.hr, end_hr, river_coords),
            "jax_observer_bitwise_equal": observer,
            "jax_completed_step": not bool(last.step_limit_hit),
        })
        snapshots.update({f"step{step + 1}_fortran_attempts": original,
                          f"step{step + 1}_jax_rain_mps": np.stack([j[-1] for j in rain_log]),
                          f"step{step + 1}_fortran_slope_pre_out_m": hs, f"step{step + 1}_jax_slope_pre_out_m": jhs,
                          f"step{step + 1}_fortran_river_pre_out_m": hr,
                          f"step{step + 1}_jax_river_pre_out_m3": jvr})
        state = ordinary[0]
    np.savez_compressed(arrays_name, slope_coordinates=slope_coords, river_coordinates=river_coords,
                        **snapshots)
    observed_end = (work / "rain-end.bin").read_bytes()
    quiet_end = (root / (name + "-quiet") / "rain-end.bin").read_bytes()
    expected_size = 8 * (3 + ns + 2 * nr)
    if len(observed_end) != expected_size or len(quiet_end) != expected_size:
        raise ValueError("Unexpected size of rain endpoint output")
    return {"steps": report, "fortran_observer_bitwise_equal": observed_end == quiet_end}


def differentiate_retry(root):
    """Exercise a real backward pass of the same external step without observers."""
    import jax
    import jax.numpy as jnp
    from rri import solver
    from rri.domain import load_case

    case = load_case(root / "retry")
    state = solver.initial_state(case.graph, case.initial)
    settings = solver.Settings(case.dt, case.river_dt, adjoint=True, limit=128)

    def outlet(log_roughness):
        params = case.params._replace(slope_n=case.params.slope_n * jnp.exp(log_roughness))
        last, _ = solver.trajectory(state, jnp.array([0], dtype=jnp.int32), case.graph, params,
                                    case.forcing, case.gauge_river, settings)
        return last.out

    value, gradient = map(float, jax.value_and_grad(outlet)(jnp.float64(0)))
    return {"out_m3": value if np.isfinite(value) else None,
            "d_out_d_log_slope_roughness": gradient if np.isfinite(gradient) else None}


def check_rain(rain, rain_adjoint, derivative):
    failures = []
    for mode, trials in (("forward", rain), ("adjoint", rain_adjoint)):
        if not trials["retry"]["steps"][0]["fortran_retry_crosses_frame_boundary"]:
            failures.append(f"{mode}: Fortran fixture did not cross a rain boundary on retry")
        for name, trial in trials.items():
            for step in trial["steps"]:
                prefix = f"{mode} {name}, external step {step['step']}"
                if step["first_different_frame_by_attempt"] is not None:
                    failures.append(f"{prefix}: frame differs at trial {step['first_different_frame_by_attempt']}")
                if step["first_different_acceptance_by_attempt"] is not None:
                    failures.append(f"{prefix}: acceptance differs at trial {step['first_different_acceptance_by_attempt']}")
                if not step["jax_completed_step"] or not step["jax_observer_bitwise_equal"]:
                    failures.append(f"{prefix}: the observed JAX result is incomplete or differs from normal execution")
    if derivative["d_out_d_log_slope_roughness"] is None or derivative["out_m3"] is None:
        failures.append("adjoint retry: nonfinite reverse-mode result")
    else:
        expected = rain["retry"]["steps"][0]["cumulative_out_m3"]["jax"]
        if not np.isclose(derivative["out_m3"], expected, rtol=1e-12, atol=1e-8):
            failures.append("adjoint retry: differentiated outlet differs from the forward outlet")
    return failures




def prepare_rain(root, source):
    base = {
        67: "integer rain_end\n",
        598: "open(newunit=rain_end,file='rain-end.bin',access='stream',form='unformatted',status='replace')\n",
        991: f"""if (t == {STEPS}) then
  write(rain_end) time, rain_sum, sout, hr_idx, hs_idx, qr_ave_idx
  close(rain_end)
  stop
endif
""",
    }
    observed = {
        67: "integer rain_phase, rain_trial, rain_k\n" + base[67],
        598: base[598] + """open(newunit=rain_phase,file='rain-phase.bin',access='stream',form='unformatted',status='replace')
open(newunit=rain_trial,file='rain-trial.bin',access='stream',form='unformatted',status='replace')
write(rain_phase) riv_count,slo_count,area,area_ratio_idx,slo_idx2i,slo_idx2j,riv_idx2i,riv_idx2j,domain_slo_idx,domain_riv_idx
""",
        821: "write(rain_trial) t,time,ddt,itemp,t_rain(itemp),errmax,qp_t_idx\n",
        971: """write(rain_phase) t, rain_sum, sout, hs_idx
write(rain_phase) (hr(riv_idx2i(rain_k),riv_idx2j(rain_k)),rain_k=1,riv_count)
""",
        991: "write(rain_phase) sout, hs_idx, hr_idx\n" + base[991],
    }
    instrument(source / "RRI.f90", root / "rain-observed.f90", observed)
    instrument(source / "RRI.f90", root / "rain-quiet.f90", base)
    for name in RAIN_TRIALS:
        work = root / name
        prepare_rain_case(work, source, name)
        (work / "out").mkdir(exist_ok=True)
        shutil.copytree(work, root / (name + "-quiet"))


def prepare_rain_case(work, source, name):
    template = source.parents[1] / "cases" / "rectangle" / "input"
    if not template.is_dir():
        raise FileNotFoundError(f"Coupling requires the official rectangle input: {template}")
    shutil.copytree(template, work)
    control = Control(work)
    for line, values in {
        10: (1,), 11: (1 if name == "calendar" else 20,), 12: (1 if name == "calendar" else 5,), 13: (4,),
        14: (251,), 15: (1,), 16: (200, 300),
        21: (0.4 if name == "calendar" else 0.1,), 38: (10,), 39: (3.140625,), 40: (0,), 41: (1,), 42: (0,),
        43: (5,), 44: (0,), 51: (1, 1, 0, 0), 52: ("./init/slope-depth.txt",), 53: ("./init/river-depth.txt",),
    }.items():
        control.set(line, *values)
    control.save()
    _, acc = load_grid(control.file(5))
    _, direction = load_grid(control.file(6))
    river = (acc > control.scalar(38)) & (direction > 0)
    control.file(53).parent.mkdir(exist_ok=True)
    np.savetxt(control.file(53), np.where(river, 1.125, 0.0), fmt="%.17g")
    slope = np.zeros(acc.shape)
    if name == "retry":
        slope[1, 2] = 30.0
    np.savetxt(control.file(52), slope, fmt="%.17g")
    boundary = 2 if name == "calendar" else 15
    control.file(3).write_text(f"0 2 1\n900 1800\n{boundary} 2 1\n36 72\n3600 2 1\n360 720\n")


def check_rain_observers(forward, adjoint):
    failures = []
    for mode, trials in (("forward", forward), ("adjoint", adjoint)):
        for name, trial in trials.items():
            if not trial["fortran_observer_bitwise_equal"]:
                failures.append(f"{mode} {name}: the Fortran observer changed the outlet results")
            for step in trial["steps"]:
                if not step["both_reset_outlets_to_zero"]:
                    failures.append(f"{mode} {name}, step {step['step']}: outlet reset differs")
    return failures
