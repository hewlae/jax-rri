"""Regenerate the T04-evidence two-step coupled diagnostic."""
import json
import os
from pathlib import Path
import shutil
import subprocess

_MOD2_SHA256 = "374c2442ab37f7f71beba3514dbef693505d787b6f356e099f4fce8a15d0f158"
_MODES = ("record", "quiet-prefix", "quiet", "first-window")


def prepare(root: Path, source: Path) -> None:
    from rri.casefiles import Control, inventory, sha256_file, write_json

    from .coupling import _SOURCE_HASHES
    from .coupling_rain import prepare_rain_case
    from .linked_source import prepare_sources

    for name, expected in {**_SOURCE_HASHES, "RRI_Mod2.f90": _MOD2_SHA256}.items():
        if sha256_file(source / name) != expected:
            raise ValueError(f"Unexpected original RRI source for linked evidence: {name}")
    inputs = root / "input"
    prepare_rain_case(inputs, source, "retry")
    control = Control(inputs)
    control.set(25, 2.5e-6)
    control.set(43, 0.06)
    control.save()
    for mode in _MODES:
        shutil.copytree(inputs, root / mode)
        (root / mode / "out").mkdir(exist_ok=True)
    generated = root / "source"
    generated.mkdir()
    prepare_sources(generated, source)
    write_json(root / "linked-input.json", {
        "fixture_inputs": inventory(inputs),
        "sources": inventory(generated),
        "duration_seconds": 40,
        "quiet_rule_source_sha256": {"RRI.f90": _SOURCE_HASHES["RRI.f90"], "RRI_Mod2.f90": _MOD2_SHA256},
    })


def run_ifx(root: Path, compiled: Path) -> None:
    root = root.resolve()
    compiled = compiled.resolve()
    build_dir = root / "build"
    build_dir.mkdir()
    common = sorted(path for path in compiled.glob("*.o") if path.name != "RRI.o")
    linked = [path for path in common if path.name != "RRI_RivSlo.o"]
    env = os.environ | {"OMP_NUM_THREADS": "1", "TZ": "UTC"}

    with (root / "linked-ifx.log").open("wb") as log:
        def build(*args):
            subprocess.run(["ifx", "-O3", "-qopenmp", *args], cwd=build_dir, env=env, check=True,
                           stdout=log, stderr=subprocess.STDOUT)

        for name in ("exchange-trace", "record-exchange", "slope-events", *_MODES):
            build(f"-I{compiled}", "-I.", "-c", root / "source" / f"{name}.f90", "-o", f"{name}.o")
        for mode in _MODES:
            objects = common
            if mode in ("record", "first-window"):
                objects = [*linked, "exchange-trace.o", "record-exchange.o"]
            if mode == "first-window":
                objects = ["slope-events.o", *objects]
            executable = build_dir / f"run-{mode}"
            build("-o", executable, f"{mode}.o", *objects)
            with (root / mode / "intel.log").open("wb") as output:
                subprocess.run([executable], cwd=root / mode, env=env, check=True,
                               stdout=output, stderr=subprocess.STDOUT)


def compare(root: Path) -> dict:
    from rri.casefiles import inventory

    from .hydraulic import Gates
    from .linked_comparison import compare_coupled

    metadata = json.loads((root / "linked-input.json").read_text())
    if inventory(root / "source") != metadata["sources"]:
        raise ValueError("Generated linked evidence sources changed")
    gates = Gates(root)
    gates.observations["quiet_rule_source_sha256"] = metadata["quiet_rule_source_sha256"]
    compare_coupled(root, gates, metadata)
    return gates.finish()
