"""Test integration refinement and failure on unmet river accuracy."""

from dataclasses import replace

import jax.numpy as jnp
import numpy as np

from ...execution import check_state, solve_small
from ...solver import Settings, initial_state, snapshot_step, trajectory
from ..comparison.metrics import metrics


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


def verify_refinement(converging, settings):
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
    return refinement, refinement_pass


def verify_coupling_refinement(split_case):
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
    return split_refinement, split_pass
