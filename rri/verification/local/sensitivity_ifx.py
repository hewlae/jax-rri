"""Run paired basin diagnostics in the ifx container."""

import json
import re
import shutil

from rri.casefiles import fingerprint, inventory, sha256_file

from .basin import compile_probe, run_observer


def _runs(root):
    if any(path.is_symlink() for path in root.rglob("*")):
        raise ValueError("Unexpected symlink in sensitivity inputs")
    runs = json.loads((root / "plan.json").read_text())["runs"]
    names = set()
    for run in runs:
        name = run["name"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name in names:
            raise ValueError(f"Invalid sensitivity run name: {name}")
        names.add(name)
        if run["build"] not in ("default", "precise"):
            raise ValueError(f"Unknown sensitivity build: {run['build']}")
        record = root / name / "record"
        quiet = root / name / "quiet"
        if not (record / "river-start.bin").is_file() or inventory(record) != inventory(quiet):
            raise ValueError(f"Missing or inconsistent sensitivity inputs: {name}")
    if not runs:
        raise ValueError("Empty sensitivity plan")
    return runs


def run_builds(root, data, source, build, build_objects):
    builds = {}
    executables = {}
    for run in _runs(root):
        key = run["build"]
        if key not in builds:
            flags = build["flags"] + (" -fp-model precise" if key == "precise" else "")
            settings = {**build, "flags": flags}
            compiled = build_objects(data, source, settings)
            directory = root / f"build-{key}"
            directory.mkdir()
            shutil.copyfile(root / "basin-probe.f90", directory / "basin-probe.f90")
            executable = compile_probe(directory, compiled, ["ifx", *flags.split()])
            executables[key] = executable
            builds[key] = {
                **settings, "objects_sha256": fingerprint(inventory(compiled)),
                "executable_sha256": sha256_file(executable),
            }
        for observer in ("record", "quiet"):
            run_observer(executables[key], root / run["name"] / observer, observer)
    return builds
