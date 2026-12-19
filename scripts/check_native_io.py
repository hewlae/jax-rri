"""Check saved JAX and CUI verification runs of an hourly rectangle case."""

import argparse
import json
from pathlib import Path
import re

import numpy as np

from rri.casefiles import Control, fingerprint, inventory, load_grid, sha256_file
from rri.checkpoint import FORMAT_VERSION
from rri.domain import load_case
from rri.runtime import DEPENDENCY_FILES, PROJECT, configure_jax, package_files
from rri.solver import STORAGE_FIELDS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_record(path):
    return json.loads(path.read_text())


def read_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def check_runs(prepared, jax_run, fortran_run):
    inputs = prepared / "input"
    manifest = read_record(prepared / "manifest.json")
    jax_record = read_record(jax_run / "run.json")
    native_record = read_record(fortran_run / "run.json")
    hashes = inventory(inputs)
    require(jax_record["status"] == native_record["status"] == "success", "Expected two successful runs")
    require(jax_record["case"] == native_record["case"] == manifest and hashes == manifest["inputs"],
            "Run provenance disagrees with the prepared inputs")
    work = fortran_run / "work"
    work_files = inventory(work)
    require(all(work_files.get(path) == sha for path, sha in hashes.items()), "Fortran run changed its inputs")
    require({path: sha for path, sha in work_files.items() if path not in hashes} == native_record["outputs"],
            "Fortran outputs differ from their recorded checksums")
    package = inventory(jax_run / jax_record["source_archive"])
    recorded = {path.removeprefix("rri/"): sha for path, sha in package.items() if path.startswith("rri/")}
    dependencies = {path: sha256_file(PROJECT / path) for path in DEPENDENCY_FILES}
    require(package == read_record(jax_run / "source-files.json")
            and recorded == package_files() and fingerprint(recorded) == jax_record["project_source_sha256"]
            and all(package.get(path) == sha for path, sha in dependencies.items())
            and dependencies["uv.lock"] == jax_record["uv_lock_sha256"],
            "JAX archived package differs from its recorded or current source")
    settings = jax_record["settings"]
    require(jax_record["checkpoint_format_version"] == FORMAT_VERSION
            and jax_record["checkpoint_river_state"] == "state_hr (m)"
            and jax_record["backend"] == "cpu" and jax_record["float64"]
            and settings["river_average"] == "legacy" and settings["river_flux_rtol"] is None
            and not settings["absolute_error"] and not settings["adjoint"],
            "Expected a CPU binary64 JAX run with compatibility settings")

    case = load_case(inputs)
    control = Control(inputs)
    _, dem = load_grid(control.file(4))
    _, accumulation = load_grid(control.file(5))
    active = dem > -100
    river = active & (accumulation > control.scalar(38))
    locations = [line.split() for line in control.file(100).read_text().splitlines() if line.strip()]
    names = [name for name, _, _ in locations]
    coordinates = [(int(row) - 1, int(col) - 1) for _, row, col in locations]
    require(bool(coordinates), "Expected at least one river gauge")
    cells = tuple(zip(*coordinates, strict=True))
    require(len(set(coordinates)) == len(coordinates) and tuple(names) == case.gauge_names
            and np.array_equal(case.slope_index >= 0, active)
            and np.array_equal(np.flatnonzero(active)[case.graph.river_cell], np.flatnonzero(river))
            and np.array_equal(np.flatnonzero(river)[case.gauge_river], np.ravel_multi_index(cells, active.shape)),
            "Loaded cell and gauge order disagrees with the input grids and locations")
    steps = case.snapshots
    seconds = steps * case.dt
    require(np.array_equal(seconds, np.arange(3600, 3600 * int(control.scalar(10)) + 1, 3600))
            and len(steps) == int(control.scalar(13)) and steps[-1] == case.steps,
            "Expected hourly snapshots including the last external step")
    f_settings = native_record["settings"]
    require(f_settings["slope_dt_seconds"] == settings["dt"] == case.dt
            and f_settings["steps"] == case.steps and f_settings["snapshot_steps"] == steps.tolist(),
            "Run metadata disagrees with the snapshot schedule")
    actual_times = [
        (int(step), float(time))
        for step, time in re.findall(r"OUTPUT\s*:\s*(\d+)\s+([0-9.]+)", (fortran_run / "run.log").read_text())
    ]
    require(actual_times == list(zip(steps, seconds, strict=True)), "Wrong Fortran output times")

    q, h, storage = (np.loadtxt(work / name, ndmin=2) for name in
                     ("hydro.txt", "hydro_hr.txt", control.record(97)))
    series = read_arrays(jax_run / "series.npz")
    require(np.array_equal(series["time_seconds"], seconds) and series["gauge_names"].tolist() == names
            and np.array_equal(series["active"], active), "Wrong JAX times, gauge order, or active mask")
    require(q.shape == h.shape == (len(steps), len(names) + 1)
            and np.array_equal(q[:, 0], seconds) and np.array_equal(h[:, 0], seconds),
            "Wrong Fortran hydrograph columns or times")
    require(series["stage"].shape == series["discharge"].shape == (len(steps), len(names))
            and series["storage_fields"].tolist() == list(STORAGE_FIELDS)
            and series["storage"].shape == (case.steps, len(STORAGE_FIELDS))
            and storage.shape == (case.steps + 1, 10), "Wrong hydrograph or storage dimensions")
    require(all(np.isfinite(values).all() for values in
                (q, h, storage, series["storage"], series["discharge"], series["stage"])),
            "Nonfinite saved series")

    for number, step in enumerate(steps, start=1):
        snapshot = read_arrays(jax_run / f"snapshot-{number:06d}.npz")
        checkpoint = read_arrays(jax_run / f"checkpoint-{step:06d}.npz")
        require(checkpoint["version"].item() == FORMAT_VERSION
                and snapshot["step"].item() == checkpoint["step"].item() == step
                and checkpoint["signature"].item() == jax_record["resume_signature"],
                f"Checkpoint or snapshot metadata differs at step {step}")
        for field, line in (("hs", 88), ("hr", 89), ("qr", 91)):
            saved = snapshot[field]
            native = np.loadtxt(work / f"{control.record(line)}{number:06d}.out", ndmin=2)
            for values in (saved, native):
                require(values.shape == active.shape and np.isfinite(values).all()
                        and np.all(values[~active] == -0.1), f"Wrong {field} grid or mask at step {step}")
            if field in ("hs", "hr"):
                mask = active if field == "hs" else river
                require(np.array_equal(saved[mask], checkpoint[f"state_{field}"]),
                        f"Snapshot {field} disagrees with its checkpoint at step {step}")
            if field in ("hr", "qr"):
                jax_series, native_series = (series["stage"], h) if field == "hr" else (series["discharge"], q)
                require(np.all(saved[active & ~river] == 0) and np.all(native[active & ~river] == 0)
                        and np.array_equal(saved[cells], jax_series[number - 1])
                        and np.array_equal(native[cells], native_series[number - 1, 1:]),
                        f"Incorrect off-channel or gauge {field} at step {step}")
    require(inventory(inputs) == hashes, "Prepared inputs changed during inspection")
    return {
        "snapshot_steps": steps.tolist(), "time_seconds": seconds.tolist(),
        "gauge_names": names, "grid_shape": list(active.shape),
        "active_cells": int(active.sum()), "river_cells": int(river.sum()),
        "storage_fields": list(STORAGE_FIELDS),
        "jax_storage_rows": len(series["storage"]), "fortran_storage_rows": len(storage),
        "jax_run": str(jax_run), "fortran_run": str(fortran_run),
        "checker_sha256": sha256_file(Path(__file__)),
    }


def main():
    configure_jax()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("jax_run", type=Path)
    parser.add_argument("fortran_run", type=Path)
    args = parser.parse_args()
    print(json.dumps(check_runs(args.prepared.resolve(), args.jax_run.resolve(), args.fortran_run.resolve()), indent=2))


if __name__ == "__main__":
    main()
