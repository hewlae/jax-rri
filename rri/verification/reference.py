"""Build and run the unmodified Fortran source in Docker."""

from datetime import datetime, timezone
from pathlib import Path
import os
import platform
import shutil
import subprocess
import tempfile

import numpy as np

from ..casefiles import ATTRIBUTION, fingerprint, inventory, schedule, sha256_file, validate_case, write_json
from ..paths import upstream_root
from .fixtures import check_synthetic_input_files, prepare, resolve_synthetic_basin

VERSION = "1.4.2.7"
COMPILER_FLAGS = {
    "ifx": "-O3 -qopenmp",
    "gfortran": "-O3 -fopenmp -fallow-argument-mismatch -ffp-contract=off -ffree-line-length-none",
}
BINARY = "0_rri_1_4_2_7_Linux"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def build(data, compiler_name="ifx"):
    source = upstream_root(data) / "source"
    if not (source / VERSION).is_dir() or not (source / "Makefile_1_4_2_7").is_file():
        raise FileNotFoundError(f"Missing RRI-CUI source or Makefile: {source}")
    flags = COMPILER_FLAGS[compiler_name]
    compiler = subprocess.check_output([compiler_name, "--version"], text=True).splitlines()[0]
    metadata = {
        "source_version": VERSION, "source_sha256": fingerprint(inventory(source)),
        "compiler": compiler, "flags": flags, "architecture": platform.machine(),
        "image": os.environ.get("RRI_IMAGE_ID"),
    }
    key = fingerprint(metadata)[:16]
    parent = data / "builds"
    parent.mkdir(exist_ok=True)
    destination = parent / key
    if not (destination / BINARY).is_file():
        stage = Path(tempfile.mkdtemp(dir=parent, prefix=f".build-{key}-"))
        sources = stage / "source"
        shutil.copytree(source / VERSION, sources)
        with (stage / "build.log").open("wb") as log:
            subprocess.run(
                ["make", "-f", str(source / "Makefile_1_4_2_7"), f"F90={compiler_name}", f"FFLAGS={flags}"],
                cwd=sources, stdout=log, stderr=subprocess.STDOUT, check=True,
            )
        (sources / BINARY).rename(stage / BINARY)
        shutil.rmtree(sources)
        write_json(stage / "build.json", metadata | {"binary_sha256": sha256_file(stage / BINARY)})
        try:
            stage.rename(destination)
        except OSError:
            if not (destination / BINARY).is_file():
                raise
            shutil.rmtree(stage)
    return destination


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
