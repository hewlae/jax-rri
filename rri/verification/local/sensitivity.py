"""Measure sensitivity within the Fortran river solver over one A-hydraulic window."""

import json
import shutil

import numpy as np

from ...casefiles import ATTRIBUTION, fingerprint, inventory, sha256_file, write_json
from ...paths import verification_dir
from ...runtime import PROJECT, package_files, runtime_metadata
from ..reference.build import VERSION
from ..reference.execution import utc_now
from . import SOURCE_SHA256, _run_reference, basin, verified_source
from .basin_reference import instrument_main


def _variants(volume, coords, routed):
    """Preselect two diagnostic sites and six evenly spaced ranks by wet volume."""
    for name in ("baseline", "repeat", "precise"):
        yield {"name": name, "build": "precise" if name == "precise" else "default"}, volume
    wet = np.unique(routed[volume[routed] > 0])
    sites = []
    for cell in ((106, 155), basin.HOTSPOT):
        matches = wet[np.all(coords[wet] == cell, axis=1)]
        if len(matches) != 1:
            raise ValueError(f"Expected a wet routed cell at {cell}")
        sites.append(int(matches[0]))
    others = np.setdiff1d(wet, sites)
    if len(others) < 6:
        raise ValueError("Too few wet reaches for the sensitivity design")
    ranked = others[np.argsort(volume[others], kind="stable")]
    sites.extend(int(group[len(group) // 2]) for group in np.array_split(ranked, 6))
    groups = [(f"p{i:02d}", np.array([idx])) for i, idx in enumerate(sites, 1)]
    for name, indices in [*groups, ("all", wet)]:
        for suffix, direction in (("up", np.inf), ("down", -np.inf)):
            candidate = volume.copy()
            candidate[indices] = np.nextafter(volume[indices], direction)
            changes = candidate[indices] - volume[indices]
            settings = {
                "name": f"{name}-{suffix}", "build": "default", "changed_cells": len(indices),
                "direction": suffix, "max_abs_delta_m3": float(np.max(np.abs(changes))),
            }
            if len(indices) == 1:
                settings["cell_1based"] = coords[indices[0]].tolist()
            yield settings, candidate


def _check_parent(parent, official, driver):
    report = json.loads((parent / "comparison.json").read_text())
    meta = json.loads((parent / "basin-inputs.json").read_text())
    reference = json.loads((parent / "reference.json").read_text())
    if not (report["probe"] == "basin" and report["checks"] == ["A-hydraulic"]
            and report["status"] in ("passed", "failed") and report["reference_version"] == VERSION
            and report["reference"] == reference and reference["source_sha256"] == SOURCE_SHA256
            and meta["case"] == "solo30s" and meta["completed_before_window"] == basin.COMPLETED_STEPS
            and meta["shared_state_sha256"] == report["inputs"]["shared-state.npz"]
            and inventory(official) == meta["official_inputs"]):
        raise ValueError("Expected a completed local basin run with matching Solo 30s inputs")
    for file in ("shared-state.npz", "basin-inputs.json", "basin-probe.f90"):
        actual = sha256_file(driver if file == "basin-probe.f90" else parent / file)
        if not actual == report["inputs"][file] == reference["files"][file]:
            raise ValueError(f"Changed basin input: {file}")
    return meta


def prepare(root, parent, source):
    driver = root / "basin-probe.f90"
    instrument_main(source / "RRI.f90", driver)
    template = root / "input"
    case, official, slope, river = basin.prepare_case(template, source)
    meta = _check_parent(parent, official, driver)
    with np.load(parent / "shared-state.npz", allow_pickle=False) as state:
        if state["step"] != basin.COMPLETED_STEPS:
            raise ValueError("Unexpected checkpoint time")
        volume, hs, infiltration = state["state_vr"], state["state_hs"], state["state_infiltrated"]
    if volume.dtype != np.dtype("<f8"):
        raise ValueError("Expected float64 starting volumes for one-ULP perturbations")
    interval = [case.dt * step for step in (basin.COMPLETED_STEPS, basin.COMPLETED_STEPS + 1)]
    if meta["interval_s"] != interval:
        raise ValueError("Unexpected basin interval")
    runs = []
    for spec, candidate in _variants(volume, river, case.graph.river.source):
        record = root / spec["name"] / "record"
        shutil.copytree(template, record)
        start = record / "river-start.bin"
        basin._write_start(start, case.shape, slope, river, candidate, hs, infiltration, *basin.TRIALS["adaptive"])
        if spec["name"] == "baseline" and inventory(record) != meta["inputs"]["adaptive"]:
            raise ValueError("Reconstructed baseline differs from the original basin inputs")
        (record / "out").mkdir()
        shutil.copytree(record, record.parent / "quiet")
        runs.append({**spec, "start_sha256": sha256_file(start)})
    plan = {
        "runs": runs, "shape": [*case.shape, len(river), len(slope)], "interval_s": interval,
        "basin_inputs_sha256": sha256_file(parent / "basin-inputs.json"),
        "shared_state_sha256": sha256_file(parent / "shared-state.npz"),
    }
    write_json(root / "plan.json", plan)
    return plan, case, volume, river


def _jax_context(root, plan, case, volume, coords):
    from ...solver import Settings, river_storage_area
    from .basin_comparison import adaptive, read_geometry, shared_geometry
    from .sensitivity_metrics import endpoint_differences

    base = root / "baseline/record"
    native = read_geometry(base / "river-geometry.bin", tuple(plan["shape"]))
    if not np.array_equal(native["river_coords"], coords):
        raise ValueError("JAX and ifx river cell order differs")
    expected = np.fromfile(base / "river-end.bin", dtype="<f8")[1:].reshape(3, -1)
    settings = Settings(case.dt, case.river_dt)
    result = {}
    for name, (graph, params) in (("native", (case.graph, case.params)), ("shared", shared_geometry(case, native))):
        end, integral, incomplete, count, _ = adaptive(volume, float(plan["interval_s"][0]), graph, params, settings, None)
        if bool(incomplete):
            raise ArithmeticError("JAX did not finish the sensitivity window")
        final = np.stack((end, end / river_storage_area(graph), integral / case.dt))
        result[name] = {"attempts": int(count), "endpoint": endpoint_differences(expected, final, coords)}
    return result


def run(data, parent):
    from .sensitivity_metrics import summarize

    root = verification_dir(data, "local-sensitivity-")
    path = root / "comparison.json"
    record = {
        "attribution": ATTRIBUTION, "derived_program": "Modified RRI-CUI river probe and JAX-RRI",
        "reference_version": VERSION, "started_at": utc_now(), "status": "running",
        "runtime": runtime_metadata(), "package_sha256": fingerprint(package_files()),
        "helper_sha256": sha256_file(PROJECT / "scripts/ifx"),
    }
    write_json(path, record)
    print(f"Sensitivity: {root}", flush=True)
    try:
        plan, case, volume, coords = prepare(root, parent, verified_source(data))
        inputs = inventory(root)
        reference = _run_reference(root, "sensitivity")
        if any(reference["files"].get(k) != v for k, v in inputs.items() if k != path.name):
            raise ValueError("Prepared sensitivity input changed")
        record.update(plan=plan, builds=reference["builds"], reference_sha256=sha256_file(root / "reference.json"))
        record["results"] = summarize(root, plan)
        record["jax"] = _jax_context(root, plan, case, volume, coords)
        record["status"] = "completed"
    except Exception as error:
        record.update(status="error", error=str(error))
        raise
    finally:
        record["finished_at"] = utc_now()
        write_json(path, record)
    return path
