"""Prepare registered reference cases and their reproducible variants."""

from decimal import Decimal
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from ..casefiles import ATTRIBUTION, Control, LAND_FIELDS, fingerprint, inventory, load_grid, rain_frames, sha256_file, write_json
from ..paths import upstream_root
from .random_basin import random_basin
from .synthetic_basin import SYNTHETIC_BASINS, SYNTHETIC_CASE, write_synthetic_basin

CASES = ("rectangle", "solo15s", "solo30s")
SCALAR_FIELDS = {
    "eight_directions": 9, "river_n": 18, "river_threshold": 38, "levee": 43, "levee_threshold": 44,
}
VARIANTS = {
    "rectangle-wet": {"rain_scale": 1.75, "slope_n": 0.32},
    "rectangle-infiltration": {"rain_scale": 2.0, "slope_n": 0.45, "soil_depth": 0.3, "ksv": 2.5e-6},
    "rectangle-subsurface": {"rain_scale": 2.0, "ka": 0.001, "matrix_porosity": 0.12},
    "rectangle-four-directions": {"eight_directions": 0},
    "rectangle-kinematic": {"diffusion": 0, "river_threshold": 10},
    **{
        f"rectangle-crest-{name}": {
            "river_threshold": 10, "levee": 0.06, "levee_threshold": 0, "crest_offset": offset,
            "rain_scale": 0.0,
        }
        for name, offset in (("below", -0.0001), ("at", 0.0), ("above", 0.0001))
    },
    **{
        f"rectangle-cal-{event}{suffix}": {
            "rain_profile": profile, "river_threshold": 10, "calibration_land": True,
            "slope_n": roughness,
        }
        for event, profile in (("train", [0.0, 30.0, 8.0, 0.0]), ("holdout", [8.0, 15.0, 40.0, 4.0]))
        for suffix, roughness in (("", [0.4, 0.4]), ("-target", [0.29, 0.61]))
    },
}


REGISTERED_CASES = CASES + tuple(VARIANTS) + tuple(SYNTHETIC_BASINS)


def resolve_synthetic_basin(name):
    """Get the fixed or versioned synthetic recipe for a case name."""
    if name in SYNTHETIC_BASINS:
        return SYNTHETIC_BASINS[name]
    if name.startswith("synthetic-random-"):
        basin = random_basin(name)
        if basin is None:
            raise ValueError(f"Unknown or noncanonical synthetic scenario: {name}")
        return basin
    return None


def validate_case_name(name):
    if not isinstance(name, str) or not name.replace("-", "").replace("_", "").isalnum():
        raise ValueError(f"Unsafe scenario name: {name}")
    return name


def require_registered_case(name):
    if name not in REGISTERED_CASES and resolve_synthetic_basin(name) is None:
        raise ValueError(f"Unknown scenario: {name}")
    return name


def _case_id(inputs, changes):
    return fingerprint({"recipe": 1, "base": inputs, "changes": changes})[:16]


def check_synthetic_input_files(root, inputs):
    # The Fortran work directory also contains the solver's outputs.
    if not inputs or any(sha256_file(root / name) != digest for name, digest in inputs.items()):
        raise ValueError(f"Synthetic input does not match case provenance: {root}")


def _prepare_synthetic(data, name, basin):
    parent = data / "cases" / name
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent, prefix=".prepare-") as temporary:
        stage = Path(temporary) / "case"
        root = stage / "input"
        write_synthetic_basin(root, basin)
        inputs = inventory(root)
        case_id = _case_id(inputs, {})
        destination = parent / case_id
        if name == SYNTHETIC_CASE:
            source = "rri.verification.synthetic_basin.write_coupled_basin"
        elif name in SYNTHETIC_BASINS:
            source = "rri.verification.synthetic_basin.write_synthetic_basin"
        else:
            source = "rri.verification.random_basin.random_basin"
        manifest = {
            "case": name, "case_id": case_id,
            "source": source,
            "source_hashes": inputs, "inputs": inputs, "changes": {},
            "integer_normalizations": {}, "attribution": ATTRIBUTION,
        }
        write_json(stage / "manifest.json", manifest)
        if not destination.exists():
            try:
                stage.rename(destination)
                return destination
            except OSError:
                if not destination.is_dir():
                    raise
        saved = json.loads((destination / "manifest.json").read_text())
        if (any(saved.get(key) != manifest[key] for key in ("case", "case_id", "inputs", "changes"))
                or inventory(destination / "input") != inputs):
            raise ValueError(f"Prepared synthetic input differs from regeneration: {destination}")
    return destination


def format_floats(matrix, stream):
    np.savetxt(stream, matrix, fmt="%.17g")


def apply_variant(root, changes):
    control = Control(root)
    if changes.get("calibration_land"):
        header, dem = load_grid(control.file(4))
        land = np.where(np.indices(dem.shape)[1] < (dem.shape[1] + 1) // 2, 1, 2)
        control.set(19, 2)
        control.set(65, 1)
        for line in LAND_FIELDS.values():
            value, = control.values(line)
            control.set(line, value, value)
        with control.file(66).open("w") as stream:
            for name, value in header.items():
                stream.write(f"{name} {value:.17g}\n")
            np.savetxt(stream, land, fmt="%d")
        control.file(100).write_text("upstream 2 2\nmidreach 3 3\ndownstream 4 4\n")
    for key, value in changes.items():
        if key in LAND_FIELDS:
            control.set(LAND_FIELDS[key], *(value if isinstance(value, list) else [value]))
        elif key in SCALAR_FIELDS:
            control.set(SCALAR_FIELDS[key], value)
    if "rain_scale" in changes or "rain_profile" in changes:
        rain = control.file(3)
        replacement = rain.with_suffix(".tmp")
        with replacement.open("w") as stream:
            if "rain_profile" in changes:
                interval = 3 * 3600
                for index, value in enumerate(changes["rain_profile"]):
                    stream.write(f"{index * interval} 1 1\n{value:.17g}\n")
                stream.write(f"{36 * 3600} 1 1\n0\n")
            else:
                for timestamp, values in rain_frames(rain):
                    rows, cols = values.shape
                    stream.write(f"{timestamp} {cols} {rows}\n")
                    format_floats(changes["rain_scale"] * values, stream)
        replacement.replace(rain)
    if "crest_offset" in changes:
        header, acc = load_grid(control.file(5))
        area_km2 = header["cellsize"] ** 2 / 1e6
        initial = np.zeros_like(acc)
        row, col = 1, 1
        bank_depth = control.scalar(41) * (acc[row, col] * area_km2) ** control.scalar(42)
        initial[row, col] = bank_depth + changes["levee"] + changes["crest_offset"]
        # One second preserves proximity to the initial crest for the first exchange.
        control.set(10, 1)
        control.set(11, 1)
        control.set(12, 1)
        control.set(13, 4)
        control.set(51, 0, 1, 0, 0)
        control.set(53, "./init/river-depth.txt")
        control.file(53).parent.mkdir(exist_ok=True)
        np.savetxt(control.file(53), initial, fmt="%.17g")
    control.save()


def prepare(data, name, *, changes=None, source=None):
    basin = resolve_synthetic_basin(name)
    if basin is not None:
        if source is not None or changes is not None:
            raise ValueError(f"{name} uses only its registered generator")
        return _prepare_synthetic(data, name, basin)
    if name not in CASES + tuple(VARIANTS) and (source is None or changes is None):
        raise ValueError(f"Unknown scenario: {name}")
    validate_case_name(name)
    if source is None:
        source = upstream_root(data) / "cases" / (name if name in CASES else "rectangle") / "input"
    if not source.is_dir():
        raise FileNotFoundError(f"Missing case input: {source}")
    changes = dict(VARIANTS.get(name, {}) if changes is None else changes)
    original_hashes = inventory(source)
    case_id = _case_id(original_hashes, changes)
    destination = data / "cases" / name / case_id
    if destination.exists():
        manifest = json.loads((destination / "manifest.json").read_text())
        if manifest["inputs"] != inventory(destination / "input"):
            raise ValueError(f"Prepared input has changed: {destination}")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".prepare-") as temporary:
        stage = Path(temporary) / "case"
        root = stage / "input"
        shutil.copytree(source, root)
        control = Control(root)
        normalizations = {}
        # CUI reads both values into INTEGER variables.
        for line in (38, 44):
            raw, = control.tokens(line)
            value = Decimal(raw.lower().replace("d", "e"))
            if value != int(value):
                raise ValueError(f"Expected an integer at line {line}: {raw}")
            if raw != str(int(value)):
                normalizations[str(line)] = [raw, str(int(value))]
                control.set(line, int(value))
        if normalizations:
            control.save()
        if changes:
            apply_variant(root, changes)
        write_json(stage / "manifest.json", {
            "case": name, "case_id": case_id, "source": str(source), "source_hashes": original_hashes,
            "inputs": inventory(root), "changes": changes, "integer_normalizations": normalizations,
            "attribution": ATTRIBUTION,
        })
        try:
            stage.rename(destination)
        except OSError:
            if not destination.exists():
                raise
            if (stage / "manifest.json").read_bytes() != (destination / "manifest.json").read_bytes():
                raise
    return destination
