"""Solve a prepared case in JAX and compare physical and numerical diagnostics."""

from dataclasses import replace
import json
from pathlib import Path
import shutil
import tempfile

import jax
import jax.numpy as jnp
import numpy as np

from ..casefiles import ATTRIBUTION, Control, fingerprint, inventory, sha256_file, write_json
from .fixtures import prepare
from ..checkpoint import FORMAT_VERSION, load_checkpoint, save_checkpoint, save_npz
from ..domain import load_case
from ..paths import verification_dir
from .reference import utc_now
from ..execution import check_state, solve_small
from .recording import simulate_case
from ..runtime import DEPENDENCY_FILES, PROJECT, package_files, runtime_metadata
from ..solver import RIVER_ACCURACY_FIELDS, STORAGE_FIELDS, Observation, Settings
from ..solver import crest_exchange, incident_sum, initial_state, integrate, river_rates
from ..solver import snapshot_step, trajectory




def metrics(actual, expected):
    if actual.shape != expected.shape or not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError(f"Invalid comparison arrays ({actual.shape} and {expected.shape})")
    error = actual - expected
    return {
        "count": int(error.size),
        "max_abs": float(np.max(np.abs(error), initial=0)),
        "rmse": float(np.sqrt(np.mean(error ** 2))) if error.size else 0.0,
        "mean_abs": float(np.mean(np.abs(error))) if error.size else 0.0,
        "reference_peak_abs": float(np.max(np.abs(expected), initial=0)),
        "actual_peak_abs": float(np.max(np.abs(actual), initial=0)),
    }


def summarize_snapshots(rows, key):
    values = [row[key] for row in rows]
    count = sum(item["count"] for item in values)
    return {
        "count": count,
        "max_abs": max(item["max_abs"] for item in values),
        "rmse": float(np.sqrt(sum(item["count"] * item["rmse"] ** 2 for item in values) / count)) if count else 0,
        "mean_abs": sum(item["count"] * item["mean_abs"] for item in values) / count if count else 0.0,
        "reference_peak_abs": max(item["reference_peak_abs"] for item in values),
        "actual_peak_abs": max(item["actual_peak_abs"] for item in values),
    }


def run_case(data, name, args):
    resume = args.resume
    origin = None
    if resume is None:
        prepared = prepare(data, name)
    else:
        resume = resume.resolve(strict=True)
        parent = (data / "jax" / name).resolve()
        if not resume.is_relative_to(parent) or len(resume.relative_to(parent).parts) != 3:
            raise ValueError(f"Expected a checkpoint in a JAX {name} run under {parent}")
        case_id, _, _ = resume.relative_to(parent).parts
        prepared = data / "cases" / name / case_id
        origin = json.loads((resume.parent / "run.json").read_text())
        if origin.get("checkpoint_format_version") != FORMAT_VERSION:
            raise ValueError(f"Expected checkpoint format {FORMAT_VERSION} with state_hr (m). "
                             f"Continue older checkpoints with their archived run source: {resume}")
    case_metadata = json.loads((prepared / "manifest.json").read_text())
    inputs = inventory(prepared / "input")
    if case_metadata["inputs"] != inputs:
        raise ValueError(f"Prepared input has changed: {prepared}")
    case = load_case(prepared / "input")
    settings = Settings(case.dt, case.river_dt) if origin is None else Settings(**origin["settings"])
    options = {
        key: value for key, value in {
            "epsilon": args.epsilon, "limit": args.max_attempts, "absolute_error": args.absolute_error,
            "step_scale": args.step_scale, "river_average": args.river_average,
        }.items() if value is not None
    }
    if args.river_flux_tolerance is not None:
        options["river_flux_atol"], options["river_flux_rtol"] = args.river_flux_tolerance
    if origin is not None and any(getattr(settings, key) != value for key, value in options.items()):
        raise ValueError("Resume requires the original integration settings")
    settings = replace(settings, **options)
    if not (settings.epsilon > 0 and settings.limit > 0 and 0 < settings.step_scale <= 1):
        raise ValueError("Require positive epsilon and attempt limit, and 0 < step-scale <= 1")
    if settings.river_flux_rtol is not None and not (
        np.isfinite(settings.river_flux_atol) and settings.river_flux_atol > 0
        and np.isfinite(settings.river_flux_rtol) and settings.river_flux_rtol >= 0
    ):
        raise ValueError("River flux tolerances require an absolute value greater than zero and a relative value at least zero")

    sources = package_files()
    dependencies = {name: sha256_file(PROJECT / name) for name in DEPENDENCY_FILES}
    executable = fingerprint(sources)
    runtime = runtime_metadata() | {
        "checkpoint_format_version": FORMAT_VERSION,
        "checkpoint_river_state": "state_hr (m)",
    }
    signature = fingerprint({
        "source": executable, "dependencies": dependencies, "runtime": runtime, "inputs": inputs,
        "case_id": case_metadata["case_id"], "settings": vars(settings),
    })
    if origin is not None and origin.get("resume_signature") != signature:
        raise ValueError("Resume requires the original inputs, source, locked dependencies, and native runtime. "
                         "For a Docker checkpoint, use its archived source and image.")

    parent = data / "jax" / name / case_metadata["case_id"]
    parent.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="run-", dir=parent))
    manifest = {
        "status": "running", "started_at": utc_now(), "case": case_metadata, **runtime,
        "project_source_sha256": executable, "source_archive": "source", "resume_signature": signature,
        "settings": vars(settings),
        "attribution": ATTRIBUTION, "derived_program": "Calculation results from a modified RRI implementation",
    }
    if resume is not None:
        manifest["resumed_from"] = str(resume)
    write_json(run / "run.json", manifest)
    print(f"JAX {name}: {run}", flush=True)
    try:
        archive = run / manifest["source_archive"]
        for relative in (*DEPENDENCY_FILES, *(f"rri/{name}" for name in sources)):
            target = archive / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(PROJECT / relative, target)
        archived = inventory(archive)
        if archived != (dependencies | {f"rri/{name}": sha for name, sha in sources.items()}):
            raise ValueError("Source files changed during archiving")
        write_json(run / "source-files.json", archived)
        results = simulate_case(case, settings, run, signature, resume=resume)
        if package_files() != sources:
            raise ValueError("Source files changed during the calculation")
        if args.fortran is not None:
            results["fortran"] = compare(case, run, args.fortran, case_metadata)
        write_json(run / "assessment.json", results)
        manifest["status"] = "success"
    except BaseException as error:
        manifest["status"] = "failed"
        manifest["error"] = str(error)
        if (run / "failure.json").exists():
            manifest["failure_details"] = "failure.json"
        raise
    finally:
        manifest["finished_at"] = utc_now()
        write_json(run / "run.json", manifest)
    return run




def compare(case, jax_run, fortran, case_metadata):
    reference = json.loads((fortran / "run.json").read_text())
    if reference["status"] != "success" or reference["case"]["inputs"] != case_metadata["inputs"]:
        raise ValueError("Fortran comparison requires a completed run with matching input hashes")
    work = fortran / "work"
    active = case.slope_index >= 0
    actual_max = np.zeros_like(case.graph.elevation)
    reference_max = actual_max.copy()
    river = case.graph.river_cell[~case.graph.river_outlet]
    snapshots = []
    for index, step in enumerate(case.snapshots, start=1):
        with np.load(jax_run / f"snapshot-{index:06d}.npz") as result:
            if int(result["step"]) != step:
                raise ValueError("Snapshot timestamp does not match case schedule")
            actual = {key: result[key][active] for key in ("hs", "hr", "qr")}
        expected = {key: np.loadtxt(work / "out" / f"{key}_{index:06d}.out", ndmin=2)[active]
                    for key in actual}
        actual_max = np.maximum(actual_max, actual["hs"])
        reference_max = np.maximum(reference_max, expected["hs"])
        row = {key: metrics(actual[key], expected[key]) for key in actual}
        row.update({f"{key}_river": metrics(actual[key][river], expected[key][river]) for key in ("hr", "qr")})
        snapshots.append(row)
    reference_storage = np.loadtxt(work / "out/storage.dat", ndmin=2)[1:]
    reference_columns = (0, 3, 4, 5, 6, 7, 8)
    with np.load(jax_run / "series.npz") as series:
        storage = series["storage"]
        times = series["time_seconds"]
        q, hr = series["discharge"], series["stage"]
    initial_volume = np.loadtxt(work / "out/storage.dat", max_rows=1)[4]
    total = max(float(reference_storage[-1, 0] + initial_volume), 1)
    result = {
        "run": str(fortran), "build": reference["build"],
        "attribution": ATTRIBUTION, "derived_program": "Includes results from a modified RRI implementation",
        "hydro": metrics(q, load_hydro(work / "hydro.txt", times)),
        "hydro_stage": metrics(hr, load_hydro(work / "hydro_hr.txt", times)),
        "storage": {
            label: metrics(storage[:, index], reference_storage[:, column])
            for index, (label, column) in enumerate(zip(STORAGE_FIELDS, reference_columns, strict=True))
        },
        "fortran_max_balance_error_m3": float(np.max(np.abs(reference_storage[:, 5]))),
        "fortran_max_balance_error_scaled_by_rain": float(np.max(np.abs(reference_storage[:, 5])) / total),
        "snapshots": {
            key: summarize_snapshots(snapshots, key) for key in ("hs", "hr", "qr", "hr_river", "qr_river")
        },
        "snapshot_max_hs": metrics(actual_max, reference_max),
    }
    result["thresholds"] = parity_thresholds(case_metadata["case"], result)
    return result


def parity_thresholds(name, report):
    # The rectangle threshold corresponds to the printed 1e-5 m precision.
    limits = {
        "rectangle": {"max_hs_absolute_m": 1e-5, "max_hs_rmse_m": 1e-5},
        "solo15s": {"max_hs_absolute_m": 0.04, "max_hs_rmse_m": 0.001},
        "solo30s": {"max_hs_absolute_m": 0.04, "max_hs_rmse_m": 0.001,
                    "gauge_q_rmse_m3s": 0.3, "gauge_stage_rmse_m": 0.001},
    }.get(name, {})
    hr, qr = (report["snapshots"][key] for key in ("hr_river", "qr_river"))
    if name in ("solo15s", "solo30s"):
        # Tolerance floors come from the older comparison targets. Peak-relative
        # terms account for the wider dynamic range across interior reaches.
        limits.update({
            "river_q_rmse_m3s": max(0.3, 0.001 * qr["reference_peak_abs"]),
            "river_q_max_abs_m3s": max(1, 0.01 * qr["reference_peak_abs"]),
            "river_stage_rmse_m": max(0.001, 0.002 * hr["reference_peak_abs"]),
            "river_stage_max_abs_m": max(0.04, 0.01 * hr["reference_peak_abs"]),
        })
    values = {
        "max_hs_absolute_m": report["snapshot_max_hs"]["max_abs"],
        "max_hs_rmse_m": report["snapshot_max_hs"]["rmse"],
        "gauge_q_rmse_m3s": report["hydro"]["rmse"],
        "gauge_stage_rmse_m": report["hydro_stage"]["rmse"],
        "river_q_rmse_m3s": qr["rmse"],
        "river_q_max_abs_m3s": qr["max_abs"],
        "river_stage_rmse_m": hr["rmse"],
        "river_stage_max_abs_m": hr["max_abs"],
    }
    return {metric: {"limit": limit, "observed": values[metric], "passed": values[metric] <= limit}
            for metric, limit in limits.items()}


def compare_saved(data, jax_run, fortran, *, check=False):
    record = json.loads((jax_run / "run.json").read_text())
    if record["status"] != "success":
        raise ValueError("JAX simulation is incomplete")
    meta = record["case"]
    prepared = data / "cases" / meta["case"] / meta["case_id"]
    if inventory(prepared / "input") != meta["inputs"]:
        raise ValueError("Prepared input changed after the JAX run")
    result = compare(load_case(prepared / "input"), jax_run, fortran, meta)
    output = verification_dir(data, "compare-") / "comparison.json"
    result.update(jax_run=str(jax_run.resolve()), comparator_runtime=runtime_metadata())
    write_json(output, result)
    if check:
        if not result["thresholds"]:
            raise ValueError(f"No parity thresholds defined for {meta['case']}; report: {output}")
        failures = [key for key, record in result["thresholds"].items() if not record["passed"]]
        if failures:
            raise ArithmeticError(f"Reference comparison failed for {', '.join(failures)}; report: {output}")
    return output


def load_hydro(path, times):
    data = np.loadtxt(path, ndmin=2)
    if not np.array_equal(data[:, 0], times):
        raise ValueError(f"Fortran and JAX hydrograph timestamps disagree: {path}")
    return data[:, 1:]




def verify_reach_accounting(case):
    graph = case.graph
    initial = jnp.asarray(graph.river_area * np.where(graph.river_outlet, 0.0, 0.15))
    start = jnp.float64(0.0)
    interval = 60

    def rhs(_):
        return lambda volume: river_rates(volume, case.params, graph), 0.0

    errors = {}
    for average in ("legacy", "runge-kutta"):
        settings = Settings(interval, 5, epsilon=1e-5, absolute_error=True, river_average=average)
        volume, flux, exhausted, _, _ = integrate(
            initial, jnp.zeros_like(initial), rhs, graph.river_area, start, 5.0, 0.1, settings, river=True,
        )
        reconstructed = initial + incident_sum(flux[graph.river.source], graph.river, initial.size)
        error = float(jnp.max(jnp.abs(volume - reconstructed)))
        if bool(exhausted) or not np.isfinite(error):
            raise ArithmeticError("Invalid river discharge accounting test")
        errors[average] = error
    return {
        "duration_s": interval, "max_per_reach_volume_residual_m3": errors,
        "absolute_tolerance_m3": 1e-10, "passed": errors["runge-kutta"] < 1e-10,
    }


def verify_restart(case, root):
    split, end = 6, 12
    case = replace(case, steps=end, snapshots=np.array([split, end]),
                   params=case.params._replace(ksv=np.full_like(case.params.ksv, 2.5e-7)))
    settings = Settings(case.dt, case.river_dt)
    signature = "restart-verification"
    continuous, resumed = root / "continuous", root / "resumed"
    continuous.mkdir()
    resumed.mkdir()
    baseline = simulate_case(case, settings, continuous, signature)
    checkpoint = continuous / f"checkpoint-{split:06d}.npz"

    args = (case.graph, case.params, case.forcing, case.gauge_river, settings)
    first, _ = trajectory(initial_state(case.graph, case.initial), np.arange(split - 1, dtype=np.int32), *args)
    first, _, _ = snapshot_step(first, jnp.int32(split - 1), *args)
    step, restored, _ = load_checkpoint(checkpoint, first, signature)
    bits_match = all(np.asarray(a).tobytes() == b.tobytes() for a, b in zip(first, restored, strict=True))
    repeated = simulate_case(case, settings, resumed, signature, resume=checkpoint)

    files = ("series.npz", "snapshot-000001.npz", "snapshot-000002.npz", f"checkpoint-{end:06d}.npz")
    exact = {name: (continuous / name).read_bytes() == (resumed / name).read_bytes() for name in files}
    wet_slope = int(np.count_nonzero(restored.hs))
    wet_river = int(np.count_nonzero(restored.hr))
    with np.load(checkpoint, allow_pickle=False) as stored:
        depth_format = stored["version"].item() == FORMAT_VERSION and "state_hr" in stored and "state_vr" not in stored
    wet_soil = int(np.count_nonzero(restored.infiltrated))
    return {
        "split_step": step, "total_steps": end, "state_field_count": len(first), "state_roundtrip_bitwise": bits_match,
        "checkpoint_format_version": FORMAT_VERSION, "river_depth_checkpoint": depth_format,
        "nonzero_slope_cells": wet_slope, "nonzero_river_cells": wet_river, "nonzero_infiltration_cells": wet_soil,
        "output_files_byte_equal": exact, "assessment_equal": baseline == repeated,
        "passed": bool(step == split and depth_format and bits_match and all(exact.values()) and baseline == repeated
                       and wet_slope and wet_river and wet_soil),
    }


def verify_river_accuracy_failure(case):
    settings = Settings(case.dt, case.river_dt, limit=128, river_average="runge-kutta",
                        river_flux_atol=1e-16, river_flux_rtol=0.0)
    args = (case.graph, case.params, case.forcing, case.gauge_river)
    start, _, _ = snapshot_step(initial_state(case.graph, case.initial), jnp.int32(0), *args, settings)
    check_state(start)
    results = {}
    for mode, adjoint in (("forward", False), ("adjoint", True)):
        failed, observed = trajectory(start, np.arange(1, 4, dtype=np.int32), *args, replace(settings, adjoint=adjoint))
        completed = failed._replace(step_limit_hit=start.step_limit_hit, river_accuracy_step=start.river_accuracy_step,
                                    river_accuracy=start.river_accuracy)
        unchanged = all(np.asarray(a).tobytes() == np.asarray(b).tobytes()
                        for a, b in zip(start, completed, strict=True))
        _, dt, depth, flux, _ = np.asarray(failed.river_accuracy)
        invalid_obs = all(np.isnan(field).all() for field in observed)
        results[mode] = {
            "failed_external_step": int(failed.river_accuracy_step), "attempted_dt_s": float(dt),
            "depth_error_ratio": float(depth), "flux_error_ratio": float(flux), "state_retained": unchanged,
            "observations_invalid": invalid_obs,
            "passed": bool(failed.step_limit_hit and failed.river_accuracy_step == 2
                           and 0 < dt <= 0.1 and flux > 1 and unchanged and invalid_obs),
        }
    return {"modes": results, "passed": all(item["passed"] for item in results.values())}


def verify_rain_conversion(prepared, case):
    rain_mmh = (0.0, 0.042, 0.167, 2.167, 8.333)
    # Saved binary64 input rates in Solo30s frames 1 and 2 from reference ifx.
    expected = np.array((0.0, 1.1666666666666667e-08, 4.6388888888888885e-08,
                         6.019444444444443e-07, 2.314722222222222e-06))
    times = (0, case.dt, 2 * case.dt, 3 * case.dt, case.steps * case.dt)
    with tempfile.TemporaryDirectory(prefix="rri-rain-conversion-") as temporary:
        fixture = Path(temporary) / "input"
        shutil.copytree(prepared, fixture)
        Control(fixture).file(3).write_text("".join(
            f"{time} 1 1\n{value}\n" for time, value in zip(times, rain_mmh, strict=True)
        ))
        forcing = load_case(fixture).forcing
    actual = forcing.rain
    different = np.count_nonzero(actual.view(np.uint64) != expected.view(np.uint64)[:, None], axis=1)
    return {
        "source_mm_per_hour": list(rain_mmh), "recorded_fortran_mps": expected.tolist(),
        "jax_mps": actual[:, 0].tolist(), "different_cells_by_frame": different.tolist(),
        "passed": bool(np.array_equal(forcing.times, times) and not np.any(different)),
    }


def verify_zero_exchange_head():
    wet = 2.0 ** -25
    depths = jnp.array([[0.0, -wet], [0.0, 0.0], [0.0, wet], [wet, 0.0], [wet, wet]])

    def unleveed_flux(depths):
        return crest_exchange(depths[0], 1.0 + depths[1], 1.0, 0.0, 0.25, 1.0)

    flux, gradient = map(np.asarray, jax.vmap(jax.value_and_grad(unleveed_flux))(depths))
    return {
        "slope_and_river_top_m": np.asarray(depths).tolist(),
        "exchange_m": flux.tolist(),
        "depth_gradient": gradient.tolist(),
        "passed": bool(np.isfinite(gradient).all() and np.array_equal(np.sign(flux), [0, 0, -1, 1, 0])),
    }


def verify(data):
    run = verification_dir(data, "run-")
    prepared = prepare(data, "rectangle-infiltration") / "input"
    case = load_case(prepared)
    rain_conversion = verify_rain_conversion(prepared, case)
    settings = Settings(case.dt, case.river_dt, limit=256, adjoint=True)

    def loss(log_factors):
        params = case.params._replace(
            slope_n=case.params.slope_n * jnp.exp(log_factors[0]),
            ksv=case.params.ksv * jnp.exp(log_factors[1]),
        )
        last, _ = solve_small(case, settings, params)
        return last.out / last.rain

    x = jnp.array([0.071, -0.121])
    params = case.params._replace(
        slope_n=case.params.slope_n * jnp.exp(x[0]), ksv=case.params.ksv * jnp.exp(x[1])
    )
    last, _ = solve_small(case, settings, params)
    check_state(last)
    value_grad, grad = jax.value_and_grad(loss)(x)
    differences = {}
    for width in (1e-4, 1e-5, 1e-6):
        directions = np.eye(len(x)) * width
        differences[str(width)] = [
            float((loss(x + bump) - loss(x - bump)) / (2 * width)) for bump in directions
        ]
    expected = np.asarray(differences[str(1e-5)])
    grad = np.asarray(grad)
    grad_pass = bool(np.allclose(grad, expected, rtol=3e-4, atol=1e-7))

    crest = 0.06
    offsets = np.array([-1e-4, 0.0, 1e-4])
    def flux(offset):
        return crest_exchange(0.01, 0.8 + crest + offset, 0.8, crest, 0.05, 2.0)
    fluxes = np.asarray(jax.vmap(flux)(offsets))
    slopes = np.asarray(jax.vmap(jax.grad(flux))(offsets))
    crest_pass = bool(np.isfinite(slopes).all() and np.allclose(fluxes[:2], 0, atol=1e-15) and fluxes[2] < 0)

    zero_exchange_head = verify_zero_exchange_head()

    converging = load_case(prepare(data, "rectangle-wet") / "input")
    refinement = []
    qois = []
    for scale in (1, 0.5, 0.25, 0.125):
        config = replace(settings, adjoint=False, absolute_error=True, epsilon=1e-5, step_scale=scale, limit=7000)
        last, observed = solve_small(converging, config)
        check_state(last)
        qois.append(np.asarray(last.hs))
        refinement.append({
            "internal_step_scale": scale, "outlet_m3": float(last.out), "max_balance_error_m3": float(last.max_balance_error),
            "mass_relative_error": float(last.max_balance_error / last.rain),
            "min_step_over_tolerance": int(last.min_step_accepts),
        })
    for row, depth in zip(refinement, qois, strict=True):
        row["final_depth_rmse_to_finest_m"] = metrics(depth, qois[-1])["rmse"]
    errors = [row["final_depth_rmse_to_finest_m"] for row in refinement[:-1]]
    refinement_pass = bool(errors[-1] <= max(errors[0], 1e-10) and max(row["mass_relative_error"] for row in refinement) < 1e-8)

    split_case = load_case(prepare(data, "rectangle-cal-train") / "input")
    river_accounting = verify_reach_accounting(split_case)
    restart = verify_restart(split_case, run)
    river_accuracy = verify_river_accuracy_failure(split_case)
    split_refinement = []
    split_states = []
    for dt in (600, 300, 150, 75):
        resolution = replace(split_case, dt=dt, river_dt=dt // 5, steps=split_case.dt * split_case.steps // dt)
        cfg = Settings(dt, resolution.river_dt, epsilon=1e-5, absolute_error=True, step_scale=60 / dt)
        final, _ = solve_small(resolution, cfg)
        check_state(final)
        split_states.append(final)
        split_refinement.append({
            "dt_seconds": dt, "slope_first_internal_step_seconds": 60, "river_first_internal_step_seconds": 12,
            "outlet_m3": float(final.out), "mass_relative_error": float(final.max_balance_error / final.rain),
        })
    finest = split_states[-1]
    for row, state in zip(split_refinement, split_states, strict=True):
        row["final_slope_depth_rmse_to_finest_m"] = metrics(np.asarray(state.hs), np.asarray(finest.hs))["rmse"]
        row["final_river_stage_rmse_to_finest_m"] = metrics(np.asarray(state.hr), np.asarray(finest.hr))["rmse"]
        row["outlet_difference_to_finest_m3"] = float(abs(state.out - finest.out))
    split_pass = bool(
        max(row["mass_relative_error"] for row in split_refinement) < 1e-8
        and all(split_refinement[-2][key] <= max(split_refinement[0][key], 1e-10) for key in (
            "final_slope_depth_rmse_to_finest_m", "final_river_stage_rmse_to_finest_m",
            "outlet_difference_to_finest_m3",
        ))
    )

    report = {
        "attribution": ATTRIBUTION, "derived_program": "Calculation results from a modified RRI implementation",
        "runtime": runtime_metadata(), "project_source_sha256": fingerprint(package_files()),
        "rain_conversion": rain_conversion,
        "finite_difference": {
            "parameters": ["log slope roughness multiplier", "log infiltration conductivity multiplier"],
            "objective": "cumulative outlet/rain", "objective_value": float(value_grad),
            "gradient": grad.tolist(), "central_differences": differences,
            "relative_error_at_1e-5": (np.abs(grad - expected) / np.maximum(np.abs(expected), 1e-12)).tolist(),
            "rtol": 3e-4, "atol": 1e-7, "passed": grad_pass,
        },
        "levee_boundary": {
            "offset_m": offsets.tolist(), "exchange_m": fluxes.tolist(), "derivative": slopes.tolist(), "passed": crest_pass,
        },
        "zero_exchange_head": zero_exchange_head,
        "refinement": refinement, "refinement_passed": refinement_pass,
        "coupling_refinement": split_refinement, "coupling_refinement_passed": split_pass,
        "river_discharge_accounting": river_accounting,
        "restart": restart,
        "river_accuracy_failure": river_accuracy,
    }
    write_json(run / "verification.json", report)
    if not (rain_conversion["passed"] and grad_pass and crest_pass and zero_exchange_head["passed"]
            and refinement_pass and split_pass
            and river_accounting["passed"] and restart["passed"] and river_accuracy["passed"]):
        raise ArithmeticError(f"Numerical verification failed; see {run}")
    return run
