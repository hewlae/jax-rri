"""Run a local parity check with fresh reference data in an isolated directory."""

import importlib
import json
import subprocess

from ...casefiles import ATTRIBUTION, fingerprint, inventory, sha256_file, write_json
from ...paths import upstream_root, verification_dir
from ..reference.build import VERSION
from ..reference.execution import utc_now


# Probe coordinates refer to this exact CUI distribution, including its Makefile.
SOURCE_SHA256 = "700fc9334a6c9012bd305b1025bd51026e286f29ee28fc6f979522b54bb6d077"
PROBES = {
    "river": ("R02",),
    "surface": ("S01", "S02", "S03", "S04", "I01"),
    "coupling": ("X01", "X02", "F01"),
    "grid": ("G02", "R03"),
    "rk": ("T03",),
    "outer": ("T05", "T05-shared", "G-minimum"),
    "basin": ("A-hydraulic",),
    "linked": ("T04-evidence",),
}


def verified_source(data):
    source = upstream_root(data) / "source"
    if fingerprint(inventory(source)) != SOURCE_SHA256:
        raise ValueError(f"Expected the original RRI-CUI {VERSION} source and Makefile at {source}")
    return source / VERSION


def probe(name):
    if name not in PROBES:
        raise ValueError(f"Unknown local check: {name}")
    return importlib.import_module(f"{__name__}.{name}")


def _run_reference(root, name):
    from ...runtime import PROJECT

    command = [str(PROJECT / "scripts/ifx"), "--local", name, str(root)]
    with (root / "ifx.log").open("wb") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    report = json.loads((root / "reference.json").read_text())
    if report["source_sha256"] != SOURCE_SHA256 or not report["files"]:
        raise ValueError("Missing or inconsistent ifx reference")
    for rel, digest in report["files"].items():
        if sha256_file(root / rel) != digest:
            raise ValueError(f"Reference changed during transfer: {rel}")
    return report


def run(data, name):
    from ...runtime import PROJECT, configure_jax, package_files, runtime_metadata

    configure_jax()
    module = probe(name)
    root = verification_dir(data, f"local-{name}-")
    path = root / "comparison.json"
    record = {
        "attribution": ATTRIBUTION, "derived_program": "Modified RRI, including instrumented reference runs",
        "probe": name, "checks": PROBES[name], "started_at": utc_now(), "status": "running",
        "runtime": runtime_metadata(), "package_sha256": fingerprint(package_files()),
        "helper_sha256": sha256_file(PROJECT / "scripts/ifx"), "reference_version": VERSION,
    }
    write_json(path, record)
    print(f"Local {name}: {root}", flush=True)
    try:
        module.prepare(root, verified_source(data))
        inputs = inventory(root)
        del inputs[path.name]
        record["inputs"] = inputs
        record["reference"] = _run_reference(root, name)
        if any(sha256_file(root / rel) != digest for rel, digest in inputs.items()):
            raise ValueError("Prepared inputs changed during the reference run")
        result = module.compare(root)
        if not isinstance(result.get("failures"), list) or len(result) < 2:
            raise ValueError("Incomplete local comparison")
        record["result"] = result
        record["status"] = "failed" if result["failures"] else "passed"
        record["finished_at"] = utc_now()
        write_json(path, record)
    except Exception as error:
        record.update(status="error", error=str(error), finished_at=utc_now())
        record.pop("result", None)
        try:
            write_json(path, record)
        except OSError as log_error:
            error.add_note(f"Could not save {path}: {log_error}")
        raise
    if result["failures"]:
        raise ArithmeticError(f"Failed {name}: {result['failures']}. See {path}")
    return path
