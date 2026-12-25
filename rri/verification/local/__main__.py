"""Build and execute a fresh probe in the ifx container."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from ...casefiles import fingerprint, inventory, write_json
from ...paths import require_data
from ..reference.build import COMPILER_FLAGS
from . import SOURCE_SHA256, probe, verified_source


def build_objects(data, source, build):
    """Only unchanged upstream objects may be shared between probe builds."""
    parent = data / "builds"
    parent.mkdir(exist_ok=True)
    cached = parent / f"local-{fingerprint(build)[:16]}"
    if not cached.exists():
        stage = Path(tempfile.mkdtemp(prefix=".local-", dir=parent))
        objects = stage / "objects"
        shutil.copytree(source, objects)
        subprocess.run(["make", "-f", str(source.parent / "Makefile_1_4_2_7"),
                        "F90=ifx", f"FFLAGS={build['flags']}"], cwd=objects, check=True)
        write_json(stage / "manifest.json", {"build": build, "files": inventory(objects)})
        stage.rename(cached)
    manifest = json.loads((cached / "manifest.json").read_text())
    if manifest != {"build": build, "files": inventory(cached / "objects")}:
        raise ValueError(f"Local reference object cache changed: {cached}")
    return cached / "objects"


def main(name, directory):
    data = require_data(ifx=True)
    root = Path(directory).resolve(strict=True)
    if root.parent != data / "verification" or not root.name.startswith(f"local-{name}-"):
        raise ValueError("Expected a fresh verification directory under RRI_DATA_ROOT")
    module = None if name == "sensitivity" else probe(name)
    source = verified_source(data)
    os.environ["OMP_NUM_THREADS"] = "1"
    build = {
        "compiler": subprocess.check_output(["ifx", "--version"], text=True).splitlines()[0],
        "flags": COMPILER_FLAGS["ifx"], "omp_threads": 1,
        "image": os.environ["RRI_IMAGE_ID"], "source_sha256": SOURCE_SHA256,
    }
    if name == "sensitivity":
        from .sensitivity_ifx import run_builds

        builds = run_builds(root, data, source, build, build_objects)
        metadata = {"source_sha256": SOURCE_SHA256, "builds": builds}
    else:
        compiled = build_objects(data, source, build)
        module.run_ifx(root, compiled)
        metadata = {**build, "objects_sha256": fingerprint(inventory(compiled))}
    write_json(root / "reference.json", {
        **metadata,
        "files": {k: v for k, v in inventory(root).items() if k not in ("comparison.json", "ifx.log")},
    })


if __name__ == "__main__":
    main(*sys.argv[1:])
