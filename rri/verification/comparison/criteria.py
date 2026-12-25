"""Acceptance limits for official and generated cases."""

import numpy as np

from ...solver import STORAGE_FIELDS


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


def synthetic_thresholds(report, storage, reference, rounding, columns, basin, rain, initial):
    limits = {}

    def limit(name, observed, bound):
        limits[name] = {"limit": bound, "observed": float(observed), "passed": bool(observed <= bound)}

    dry = initial == 0 and rain[-1] == 0
    no_infiltration_storage = basin.conductivity_mps == 0 and not any(
        depth for row in basin.infiltration_initial for depth in row
    )
    zero_volumes = ("out", "storage", "slope", "river", "infiltration") if dry else ()
    if not dry and no_infiltration_storage:
        zero_volumes = ("infiltration",)

    quantities = {
        "slope_depth_m": report["snapshots"]["hs"],
        "interior_river_depth_m": report["snapshots"]["hr_river"],
        "interior_river_discharge_m3_s": report["snapshots"]["qr_river"],
        "gauge_stage_m": report["hydro_stage"],
        "gauge_discharge_m3_s": report["hydro"],
    }
    for name, metric in quantities.items():
        limit(f"{name}_max_abs", metric["max_abs"], 5e-6)
        peaks = metric["actual_peak_abs"], metric["reference_peak_abs"]
        if dry:
            limit(f"{name}_dry_peak_abs", max(peaks), 0.0)
        elif basin.require_wet_observations and min(peaks) <= 5e-6:
            raise ValueError(f"Synthetic comparison requires nonzero {name} in both runs")

    # The Fortran balance column is printed from the unrounded solver state.
    # Check each run's residual independently, avoiding cancellation between runs.
    limit("jax_balance_max_abs_m3", np.max(np.abs(storage[:, 3])), 1e-9)
    limit("fortran_balance_max_abs_m3", np.max(np.abs(reference[1:, 5])), 1e-9)
    for index, label in enumerate(STORAGE_FIELDS):
        if label == "balance":
            continue
        column = columns[index]
        error = np.abs(storage[:, index] - reference[1:, column])
        # Allow binary64 evaluation noise in addition to half a printed digit.
        tolerance = rounding[1:, column] + 1e-12
        limit(f"{label}_max_rounding_ratio", np.max(error / tolerance), 1.0)
        if label in zero_volumes:
            limit(f"jax_{label}_zero_max_abs_m3", np.max(np.abs(storage[:, index])), 0.0)
            limit(f"fortran_{label}_zero_max_abs_m3", np.max(np.abs(reference[:, column])), 0.0)

    # Compute rain and starting volume from the generated input parameters.
    limit("jax_rain_expected_max_abs_m3", np.max(np.abs(storage[:, 0] - rain)), 1e-9)
    limit("fortran_rain_expected_max_rounding_ratio",
          np.max(np.abs(reference[1:, 0] - rain) / (rounding[1:, 0] + 1e-12)), 1.0)
    limit("jax_reconstructed_balance_max_abs_m3",
          np.max(np.abs(storage[:, 0] - storage[:, 1] - storage[:, 2] + initial)), 1e-9)
    printed_balance = reference[1:, 0] - reference[1:, 3] - reference[1:, 4] + reference[0, 4]
    balance_rounding = rounding[1:, [0, 3, 4, 5]].sum(axis=1) + rounding[0, 4] + 1e-12
    limit("fortran_reconstructed_balance_max_rounding_ratio",
          np.max(np.abs(printed_balance - reference[1:, 5]) / balance_rounding), 1.0)
    limit("fortran_initial_storage_abs_m3", abs(reference[0, 4] - initial), rounding[0, 4] + 1e-12)
    return limits
