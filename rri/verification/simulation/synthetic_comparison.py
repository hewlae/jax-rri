"""Reference comparison contract for the registered synthetic coupled basins."""

import re

import numpy as np

from ...casefiles import ATTRIBUTION
from ...solver import STORAGE_FIELDS
from ..comparison.criteria import synthetic_thresholds
from ..comparison.metrics import metrics, summarize_snapshots
from ..comparison.results import load_hydro, load_snapshot
from ..cases.official import check_synthetic_input_files
from ..cases.synthetic import (
    EXTERNAL_DT_S, GAUGE_NAMES, GAUGE_TIMES_S, GRID_SHAPE, SNAPSHOT_STEPS, STEPS,
)


def compare_synthetic(case, jax_run, fortran, metadata, reference, basin):
    work = fortran / "work"
    _check_synthetic_schedule(case, work, metadata, reference, basin)
    active = case.slope_index >= 0
    river = case.graph.river_cell[~case.graph.river_outlet]
    snapshots = []
    for index, step in enumerate(case.snapshots, start=1):
        actual, expected = load_snapshot(jax_run, work, index, step)
        for key in actual:
            _require_array(actual[key], case.shape, f"JAX {key} snapshot {index}")
            _require_array(expected[key], case.shape, f"Fortran {key} snapshot {index}")
        snapshots.append({
            "hs": metrics(actual["hs"][active], expected["hs"][active]),
            **{f"{key}_river": metrics(actual[key][active][river], expected[key][active][river])
               for key in ("hr", "qr")},
        })

    reference_rows, rounding = _load_storage(work / "out/storage.dat")
    with np.load(jax_run / "series.npz", allow_pickle=False) as series:
        storage = series["storage"]
        times = series["time_seconds"]
        q, hr = series["discharge"], series["stage"]
        if (not np.array_equal(times, GAUGE_TIMES_S)
                or not np.array_equal(series["gauge_names"], case.gauge_names)
                or not np.array_equal(series["storage_fields"], STORAGE_FIELDS)):
            raise ValueError("Invalid synthetic JAX series times, gauges or storage fields")
        _require_array(storage, (STEPS, len(STORAGE_FIELDS)), "JAX storage series")
        _require_array(q, (len(GAUGE_TIMES_S), len(GAUGE_NAMES)), "JAX discharge series")
        _require_array(hr, (len(GAUGE_TIMES_S), len(GAUGE_NAMES)), "JAX stage series")

    columns = (0, 3, 4, 5, 6, 7, 8)
    result = {
        "run": str(fortran),
        "fortran_run_manifest": str((fortran / "run.json").resolve()),
        "build": reference["build"],
        "case": metadata,
        "fortran_settings": reference["settings"],
        "attribution": ATTRIBUTION,
        "derived_program": "Includes results from a modified RRI implementation",
        "hydro": metrics(q, load_hydro(work / "hydro.txt", times)),
        "hydro_stage": metrics(hr, load_hydro(work / "hydro_hr.txt", times)),
        "storage": {
            label: metrics(storage[:, index], reference_rows[1:, column])
            for index, (label, column) in enumerate(zip(STORAGE_FIELDS, columns, strict=True))
        },
        "snapshots": {key: summarize_snapshots(snapshots, key) for key in ("hs", "hr_river", "qr_river")},
        "comparison_scope": {
            "snapshot_times_s": (case.snapshots * case.dt).tolist(),
            "slope_cells_1_based": (np.argwhere(active) + 1).tolist(),
            "interior_river_cells_1_based": (np.argwhere(active)[river] + 1).tolist(),
            "gauge_times_s": times.tolist(), "gauges": list(case.gauge_names),
            "gauge_cells_1_based": basin.gauge_cells,
            "storage_times_s": (np.arange(1, case.steps + 1) * case.dt).tolist(),
        },
        "snapshots_by_time": [{"time_s": int(step * case.dt), **row}
                              for step, row in zip(case.snapshots, snapshots, strict=True)],
    }
    seconds = np.arange(1, STEPS + 1) * EXTERNAL_DT_S
    rain = np.array([basin.cumulative_rain_m3(time) for time in seconds])
    initial = basin.initial_storage_m3
    result["expected_budget_m3"] = {"initial_storage": initial, "cumulative_rain": rain.tolist()}
    result["thresholds"] = synthetic_thresholds(result, storage, reference_rows, rounding, columns, basin, rain, initial)
    return result


def _require_array(values, shape, label):
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"Invalid {label}: expected finite values with shape {shape}")


def _check_synthetic_schedule(case, work, metadata, reference, basin):
    if any(reference["case"].get(key) != metadata[key] for key in ("case", "case_id")):
        raise ValueError("Fortran and JAX synthetic case identifiers disagree")
    check_synthetic_input_files(work, metadata["inputs"])
    expected_settings = {
        "slope_dt_seconds": EXTERNAL_DT_S, "initial_river_dt_seconds": basin.river_dt_s,
        "steps": STEPS, "snapshot_steps": list(SNAPSHOT_STEPS),
    }
    if (reference.get("settings") != expected_settings
            or case.dt != EXTERNAL_DT_S or case.river_dt != basin.river_dt_s or case.steps != STEPS
            or not np.array_equal(case.snapshots, expected_settings["snapshot_steps"])):
        raise ValueError("Invalid synthetic Fortran or JAX output schedule")
    graph = case.graph
    if (case.shape != GRID_SHAPE or not np.all(case.slope_index >= 0)
            or len(graph.river_cell) != 4 or np.count_nonzero(~graph.river_outlet) != 3
            or case.gauge_names != GAUGE_NAMES):
        raise ValueError("Invalid synthetic comparison domain")


def _load_storage(path):
    tokens = np.loadtxt(path, dtype=str, ndmin=2)
    values = tokens.astype(float)
    _require_array(values, (STEPS + 1, 10), "Fortran storage table")
    # Fortran E format has seven mantissa digits and a normalized 0.x mantissa.
    pattern = re.compile(r"[+-]?0\.([0-9]{7})[Ee]([+-][0-9]{2})")
    exponents = []
    for token in tokens.flat:
        match = pattern.fullmatch(token)
        if match is None:
            raise ValueError(f"Unexpected Fortran storage format: {token}")
        digits, exponent = match.groups()
        if (digits[0] == "0" and digits != "0000000") or (digits == "0000000" and int(exponent) != 0):
            raise ValueError(f"Unexpected Fortran storage mantissa or exponent: {token}")
        exponents.append(int(exponent))
    rounding = 0.5 * 10.0 ** (np.asarray(exponents).reshape(values.shape) - 7)
    return values, rounding
