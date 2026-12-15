"""The CPU binary64 runtime and source recorded by native JAX runs."""

from importlib.metadata import version
from pathlib import Path
import platform
import sys

import jax
import jaxlib
import numpy as np

from .casefiles import sha256_file


PROJECT = Path(__file__).resolve().parents[1]
DEPENDENCY_FILES = ("pyproject.toml", "uv.lock")


def configure_jax():
    jax.config.update("jax_platforms", "cpu")
    jax.config.update("jax_enable_x64", True)


def package_files(project=PROJECT):
    package = project / "rri"
    return {path.relative_to(package).as_posix(): sha256_file(path) for path in sorted(package.rglob("*.py"))}


def runtime_metadata():
    device = jax.devices()[0]
    return {
        "execution": "native", "platform": platform.platform(), "python": sys.version,
        "jax": jax.__version__, "jaxlib": jaxlib.__version__, "numpy": np.__version__, "scipy": version("scipy"),
        "backend": device.platform, "device": str(device), "device_kind": device.device_kind,
        "float64": jax.config.jax_enable_x64, "uv_lock_sha256": sha256_file(PROJECT / "uv.lock"),
    }
