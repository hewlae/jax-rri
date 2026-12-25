"""Execute a prepared reference case and validate its outputs."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import os
import shutil
import subprocess
import tempfile

import numpy as np

from ...casefiles import ATTRIBUTION, inventory, schedule, sha256_file, validate_case, write_json
from ..cases.official import check_synthetic_input_files, prepare, resolve_synthetic_basin
from .build import BINARY, build


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def check_outputs(root, control):
    dt, count, snapshots = schedule(control)
    flags = control.values(87)
    if flags[-1]:
        storage = np.loadtxt(root / control.record(97), ndmin=2)
        if storage.shape != (count + 1, 10) or not np.isfinite(storage).all():
            raise ValueError(f"Invalid or incomplete Fortran storage output: {storage.shape}")
    for flag, line in zip(flags[:-1], range(88, 97), strict=True):
        if flag:
            for index in range(1, len(snapshots) + 1):
                path = root / f"{control.record(line)}{index:06d}.out"
                if not path.is_file() or not path.stat().st_size:
                    raise ValueError(f"Missing Fortran snapshot: {path}")
    if control.scalar(99):
        hours = np.arange(1, count + 1) * dt
        hours = hours[hours % 3600 == 0]
        if len(hours):
            for filename in ("hydro.txt", "hydro_hr.txt"):
                table = np.loadtxt(root / filename, ndmin=2)
                if not np.array_equal(table[:, 0], hours) or not np.isfinite(table).all():
                    raise ValueError(f"Invalid or incomplete Fortran hydrograph: {filename}")


def run(data, prepared, build_root):
    from json import loads

    case = loads((prepared / "manifest.json").read_text())
    synthetic = resolve_synthetic_basin(case["case"]) is not None
    build_metadata = loads((build_root / "build.json").read_text())
    parent = data / "fortran" / case["case"] / case["case_id"]
    parent.mkdir(parents=True, exist_ok=True)
    run_root = Path(tempfile.mkdtemp(dir=parent, prefix="run-"))
    work = run_root / "work"
    manifest = {
        "status": "running", "started_at": utc_now(), "case": case, "build": build_metadata,
        "attribution": ATTRIBUTION, "omp_threads": 1,
    }
    write_json(run_root / "run.json", manifest)
    print(f"Fortran {case['case']}: {run_root}", flush=True)
    try:
        if sha256_file(build_root / BINARY) != build_metadata["binary_sha256"]:
            raise ValueError("Fortran binary does not match build provenance")
        if inventory(prepared / "input") != case["inputs"]:
            raise ValueError("Fortran input does not match case provenance")
        if synthetic and prepare(data, case["case"]) != prepared.resolve():
            raise ValueError("Fortran run requires the generated synthetic case")
        shutil.copytree(prepared / "input", work)
        control = validate_case(work)
        dt, count, snapshots = schedule(control)
        manifest["settings"] = {
            "slope_dt_seconds": dt, "initial_river_dt_seconds": int(control.scalar(12)),
            "steps": count, "snapshot_steps": snapshots.tolist(),
        }
        (work / "out").mkdir(exist_ok=True)
        with (run_root / "run.log").open("wb") as log:
            result = subprocess.run(
                [str(build_root / BINARY)], cwd=work, stdout=log, stderr=subprocess.STDOUT,
                env=os.environ | {"OMP_NUM_THREADS": "1", "TZ": "UTC"},
            )
        manifest["exit_code"] = result.returncode
        result.check_returncode()
        check_outputs(work, control)
        if synthetic:
            check_synthetic_input_files(work, case["inputs"])
        manifest["status"] = "success"
        manifest["outputs"] = {
            path: digest for path, digest in inventory(work).items() if path not in case["inputs"]
        }
    except BaseException as error:
        manifest["status"] = "failed"
        manifest["error"] = str(error)
        raise
    finally:
        manifest["finished_at"] = utc_now()
        write_json(run_root / "run.json", manifest)
    return run_root


def run_many(data, prepared, jobs):
    """Share one build and report runs in submission order."""
    build_root = build(data)
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        results = [executor.submit(run, data, root, build_root) for root in prepared]
        for result in results:
            yield result.result()
