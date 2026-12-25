"""Execute and archive a prepared JAX case, including checkpoint resumes."""

from dataclasses import replace
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from ...casefiles import ATTRIBUTION, fingerprint, inventory, sha256_file, write_json
from ...checkpoint import FORMAT_VERSION
from ...domain import load_case
from ...runtime import DEPENDENCY_FILES, PROJECT, package_files, runtime_metadata
from ...solver import Settings
from ..cases.official import prepare, resolve_synthetic_basin, validate_case_name
from ..reference.execution import utc_now
from .comparison import compare
from .recording import simulate_case


def run_case(data, name, args=None):
    validate_case_name(name)
    resume = None if args is None else args.resume
    fortran = None if args is None else args.fortran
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
    if (origin is not None and resolve_synthetic_basin(name) is not None
            and prepare(data, name) != prepared):
        raise ValueError("JAX resume requires the generated synthetic case")
    case = load_case(prepared / "input")
    settings = Settings(case.dt, case.river_dt) if origin is None else Settings(**origin["settings"])
    options = {}
    if args is not None:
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
        if fortran is not None:
            results["fortran"] = compare(case, run, fortran, case_metadata)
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
