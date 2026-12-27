"""Compile and cache the unmodified reference executable."""

from pathlib import Path
import os
import platform
import shutil
import subprocess
import tempfile

from ...casefiles import fingerprint, inventory, sha256_file, write_json
from ...paths import upstream_root

VERSION = "1.4.2.7"
COMPILER_FLAGS = {"ifx": "-O3 -qopenmp"}
BINARY = "0_rri_1_4_2_7_Linux"


def build(data):
    source = upstream_root(data) / "source"
    if not (source / VERSION).is_dir() or not (source / "Makefile_1_4_2_7").is_file():
        raise FileNotFoundError(f"Missing RRI-CUI source or Makefile: {source}")
    flags = COMPILER_FLAGS["ifx"]
    compiler = subprocess.check_output(["ifx", "--version"], text=True).splitlines()[0]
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
                ["make", "-f", str(source / "Makefile_1_4_2_7"), "F90=ifx", f"FFLAGS={flags}"],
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
