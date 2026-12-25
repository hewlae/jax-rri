"""Estimate a roughness field against observations and export CUI land-use values."""

from dataclasses import dataclass, replace
import json
from pathlib import Path
import tempfile

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from ..comparison.results import load_hydro
from ...execution import check_state, solve_small
from ...casefiles import ATTRIBUTION, Control, write_json
from ..cases.official import prepare
from ...domain import load_case
from ...paths import verification_dir
from ...solver import Settings


@dataclass
class RoughnessBasis:
    groups: np.ndarray | None
    features: np.ndarray | None
    count: int

    def spatial_field(self, nominal, coefficients):
        log_factor = coefficients[self.groups] if self.groups is not None else self.features @ coefficients
        return nominal * jnp.exp(log_factor)


def roughness_basis(case, mode="land", attributes=None):
    """Use one coefficient, a land-use partition, cell indices, or standardized covariates."""
    cells = case.graph.elevation.size
    if mode == "attributes":
        features = np.asarray(attributes, dtype=float)
        if features.ndim != 2 or features.shape[0] != cells or not np.isfinite(features).all():
            raise ValueError("Attributes must be a finite matrix in active-cell row order")
        features = np.column_stack((np.ones(cells), features))
        return RoughnessBasis(None, features, features.shape[1])
    if mode == "land":
        groups = np.unique(case.land, return_inverse=True)[1]
    elif mode == "cell":
        groups = np.arange(cells)
    elif mode == "uniform":
        groups = np.zeros(cells, dtype=int)
    else:
        raise ValueError(f"Unknown roughness basis {mode}")
    return RoughnessBasis(groups, None, int(groups.max()) + 1)


def hourly_steps(case):
    steps = np.arange(1, case.steps + 1)
    return np.flatnonzero((steps * case.dt) % 3600 == 0)


def fit_observations(case, basis, target, *, regularization=0.0, settings=None):
    """Target is [hour, gauge, (discharge m³/s, stage m)]."""
    idx = hourly_steps(case)
    shape = (len(idx), len(case.gauge_names), 2)
    if target.shape != shape or not np.isfinite(target).all() or target.size == 0:
        raise ValueError(f"Expected observations with shape {shape} and all finite values")
    if regularization < 0:
        raise ValueError("Regularization must be nonnegative")
    observation_scale = np.maximum(np.max(np.abs(target), axis=0), np.array([0.005, 0.005]))
    settings = (Settings(case.dt, case.river_dt, limit=768, adjoint=True) if settings is None
                else replace(settings, adjoint=True))
    if settings.dt != case.dt:
        raise ValueError("Calibration settings must use the case's external time step")

    def predict(x):
        roughness = basis.spatial_field(case.params.slope_n, x)
        params = case.params._replace(slope_n=roughness)
        state, result = solve_small(case, settings, params)
        prediction = jnp.stack((result.discharge[idx], result.stage[idx]), axis=-1)
        return prediction, state

    def loss(x):
        prediction, state = predict(x)
        value = jnp.mean(jnp.square((prediction - target) / observation_scale))
        value = value + regularization * jnp.mean(x ** 2)
        return jnp.where(state.step_limit_hit, jnp.nan, value), state

    differentiate = jax.jit(jax.value_and_grad(loss, has_aux=True))

    def objective(x):
        (value, state), gradient = differentiate(jnp.asarray(x))
        if bool(state.step_limit_hit):
            check_state(state)
        if not (np.isfinite(value) and np.isfinite(gradient).all()):
            raise ArithmeticError("Calibration training trajectory produced a nonfinite objective or gradient")
        return float(value), np.asarray(gradient)

    x0 = np.zeros(basis.count)
    result = minimize(objective, x0, jac=True, method="L-BFGS-B",
                      bounds=[(np.log(0.4), np.log(2.5))] * basis.count,
                      options={"maxiter": 60, "ftol": 1e-12, "gtol": 1e-9})
    f0, _ = objective(x0)
    if not np.isfinite(result.fun) or result.fun >= f0:
        raise ArithmeticError(f"Calibration did not improve training loss: {result.message}")
    return result, f0, observation_scale


def observations(path, case, expected_name=None, baseline=None):
    record = json.loads((path / "run.json").read_text())
    if record["status"] != "success":
        raise ValueError(f"Fortran run did not succeed: {path}")
    if expected_name and record["case"]["case"] != expected_name:
        raise ValueError(f"Expected {expected_name} Fortran run: {path}")
    if baseline is not None:
        source = json.loads((baseline / "manifest.json").read_text())
        for filename, digest in source["inputs"].items():
            if filename != Control.filename and record["case"]["inputs"].get(filename) != digest:
                raise ValueError(f"Calibration target disagrees on grid, forcing, or gauges: {filename}")
    times = (hourly_steps(case) + 1) * case.dt
    return np.stack((load_hydro(path / "work/hydro.txt", times), load_hydro(path / "work/hydro_hr.txt", times)), axis=-1)


def predict_event(case, roughness):
    cfg = Settings(case.dt, case.river_dt)
    state, obs = solve_small(case, cfg, case.params._replace(slope_n=roughness))
    check_state(state)
    idx = hourly_steps(case)
    return np.asarray(jnp.stack((obs.discharge[idx], obs.stage[idx]), axis=-1))


def errors(prediction, truth, observation_scale):
    result = np.sqrt(np.mean((prediction - truth) ** 2, axis=(0, 1)))
    return {"q_rmse_m3s": float(result[0]), "stage_rmse_m": float(result[1]),
            "normalized_mse": float(np.mean(((prediction - truth) / observation_scale) ** 2))}


def export_land(data, name, prepared, loaded, roughness):
    """Stock CUI accepts one slope Manning n per land-use category."""
    control = Control(prepared / "input")
    table = control.values(21)
    for label in np.unique(loaded.land):
        values = roughness[loaded.land == label]
        if not np.allclose(values, values[0], rtol=0, atol=1e-12):
            raise ValueError("Cannot represent this cell field in the existing Fortran land-use classes")
        table[label - 1] = float(values[0])
    return prepare(data, name, source=prepared / "input", changes={"slope_n": table})


def calibrate(data, case_path, train_target, holdout_target):
    parent = data / "calibration"
    parent.mkdir(exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="run-", dir=parent))
    train_input = case_path("rectangle-cal-train")
    holdout_input = case_path("rectangle-cal-holdout")
    train = load_case(train_input / "input")
    holdout = load_case(holdout_input / "input")
    if not np.array_equal(train.land, holdout.land) or not np.array_equal(train.slope_index, holdout.slope_index):
        raise ValueError("Calibration grid and land-use stay fixed across events")
    basis = roughness_basis(train)
    target = observations(train_target, train, "rectangle-cal-train-target", train_input)
    unseen = observations(holdout_target, holdout, "rectangle-cal-holdout-target", holdout_input)
    print(f"Calibrating {basis.count} land-use coefficients against {target.shape[0]} hours at {target.shape[1]} gauges", flush=True)
    fit, baseline_loss, scale = fit_observations(train, basis, target)
    print(f"Training loss: {baseline_loss:.6g} → {fit.fun:.6g}", flush=True)
    train_n = np.asarray(basis.spatial_field(train.params.slope_n, fit.x))
    holdout_n = np.asarray(basis.spatial_field(holdout.params.slope_n, fit.x))
    train_base, train_fit = predict_event(train, train.params.slope_n), predict_event(train, train_n)
    holdout_base, holdout_fit = predict_event(holdout, holdout.params.slope_n), predict_event(holdout, holdout_n)

    width = 1e-4
    changes = []
    for direction in np.eye(basis.count) * width:
        plus = predict_event(train, np.asarray(basis.spatial_field(train.params.slope_n, fit.x + direction)))
        minus = predict_event(train, np.asarray(basis.spatial_field(train.params.slope_n, fit.x - direction)))
        changes.append(((plus - minus) / (2 * width) / scale).ravel())
    singular_values = np.linalg.svd(np.asarray(changes).T, compute_uv=False)
    fitted_train = export_land(data, "rectangle-cal-train-fit", train_input, train, train_n)
    fitted_holdout = export_land(data, "rectangle-cal-holdout-fit", holdout_input, holdout, holdout_n)
    report = {
        "attribution": ATTRIBUTION, "derived_program": "Calculation results from a modified RRI implementation",
        "experiment": "Synthetic Intel Fortran observations at three river gauges. Optimize on train rain only.",
        "optimizer": {
            "converged": bool(fit.success), "iterations": int(fit.nit), "message": str(fit.message),
            "normalized_mse_baseline": baseline_loss, "normalized_mse_fit": float(fit.fun),
        },
        "log_factors": fit.x.tolist(),
        "roughness_by_class": {str(label): float(train_n[train.land == label][0]) for label in np.unique(train.land)},
        "normalized_sensitivity_singular_values": singular_values.tolist(),
        "observation_scales": scale.tolist(), "gauge_names": train.gauge_names,
        "train": {"baseline": errors(train_base, target, scale), "fit": errors(train_fit, target, scale),
                  "target_run": str(train_target), "fortran_input": str(fitted_train)},
        "holdout": {"baseline": errors(holdout_base, unseen, scale), "fit": errors(holdout_fit, unseen, scale),
                    "target_run": str(holdout_target), "fortran_input": str(fitted_holdout),
                    "baseline_input": str(holdout_input)},
    }
    write_json(run / "calibration.json", report)
    return run


def check_replay(data, calibration, fortran_baseline, fortran_fit):
    def saved_path(value):
        path = Path(value)
        if path.is_relative_to("/data"):
            return data / path.relative_to("/data")
        return path

    report = json.loads((calibration / "calibration.json").read_text())
    holdout = report["holdout"]
    baseline_input = saved_path(holdout["baseline_input"])
    fitted_input = saved_path(holdout["fortran_input"])
    case = load_case(baseline_input / "input")
    baseline = observations(fortran_baseline, case, "rectangle-cal-holdout", baseline_input)
    fitted = observations(fortran_fit, case, "rectangle-cal-holdout-fit", fitted_input)
    for directory, source in ((fortran_baseline, baseline_input), (fortran_fit, fitted_input)):
        ref = json.loads((directory / "run.json").read_text())["case"]
        expected = json.loads((source / "manifest.json").read_text())
        if ref["inputs"] != expected["inputs"]:
            raise ValueError(f"Wrong fitted or baseline input hashes in {directory}")
    truth = observations(saved_path(holdout["target_run"]), case, "rectangle-cal-holdout-target", baseline_input)
    scale = np.asarray(report["observation_scales"])
    base, fit = errors(baseline, truth, scale), errors(fitted, truth, scale)
    output = verification_dir(data, "replay-") / "fortran-replay.json"
    write_json(output, {
        "attribution": ATTRIBUTION, "calibration": str(calibration),
        "baseline_run": str(fortran_baseline), "fitted_run": str(fortran_fit),
        "baseline": base, "fit": fit, "improved": fit["normalized_mse"] < base["normalized_mse"],
    })
    return output
