"""Compare paired JAX and reference runs and enforce requested parity checks."""

import json

import numpy as np

from ...casefiles import ATTRIBUTION, inventory, write_json
from ...domain import load_case
from ...paths import verification_dir
from ...runtime import runtime_metadata
from ...solver import STORAGE_FIELDS
from ..cases.official import prepare, resolve_synthetic_basin, validate_case_name
from ..comparison.criteria import parity_thresholds
from ..comparison.metrics import metrics, summarize_snapshots
from ..comparison.results import load_hydro, load_snapshot
from .synthetic_comparison import compare_synthetic


def compare(case, jax_run, fortran, case_metadata):
    reference = json.loads((fortran / "run.json").read_text())
    if reference["status"] != "success" or reference["case"]["inputs"] != case_metadata["inputs"]:
        raise ValueError("Fortran comparison requires a completed run with matching input hashes")
    basin = resolve_synthetic_basin(case_metadata["case"])
    if basin is not None:
        return compare_synthetic(case, jax_run, fortran, case_metadata, reference, basin)
    work = fortran / "work"
    active = case.slope_index >= 0
    actual_max = np.zeros_like(case.graph.elevation)
    reference_max = actual_max.copy()
    river = case.graph.river_cell[~case.graph.river_outlet]
    snapshots = []
    for index, step in enumerate(case.snapshots, start=1):
        actual, expected = load_snapshot(jax_run, work, index, step)
        actual = {key: values[active] for key, values in actual.items()}
        expected = {key: values[active] for key, values in expected.items()}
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


def compare_saved(data, jax_run, fortran, *, check=False):
    record = json.loads((jax_run / "run.json").read_text())
    if record["status"] != "success":
        raise ValueError("JAX simulation is incomplete")
    meta = record["case"]
    name = validate_case_name(meta["case"])
    synthetic = resolve_synthetic_basin(name) is not None
    prepared = data / "cases" / name / meta["case_id"]
    if inventory(prepared / "input") != meta["inputs"]:
        raise ValueError("Prepared input changed after the JAX run")
    if synthetic and prepare(data, name) != prepared:
        raise ValueError("Comparison requires the generated synthetic case")
    result = compare(load_case(prepared / "input"), jax_run, fortran, meta)
    if synthetic:
        result["jax_provenance"] = {
            key: record[key] for key in ("project_source_sha256", "resume_signature", "settings")
        }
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
