"""Prepare registered reference cases and their reproducible variants."""

from decimal import Decimal
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from ..casefiles import ATTRIBUTION, Control, LAND_FIELDS, fingerprint, inventory, load_grid, rain_frames, write_json
from ..paths import upstream_root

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
    if name not in CASES + tuple(VARIANTS) and (source is None or changes is None):
        raise ValueError(f"Unknown scenario: {name}")
    if not name.replace("-", "").replace("_", "").isalnum():
        raise ValueError(f"Unsafe scenario name: {name}")
    if source is None:
        source = upstream_root(data) / "cases" / (name if name in CASES else "rectangle") / "input"
    if not source.is_dir():
        raise FileNotFoundError(f"Missing case input: {source}")
    changes = dict(VARIANTS.get(name, {}) if changes is None else changes)
    original_hashes = inventory(source)
    case_id = fingerprint({"recipe": 1, "base": original_hashes, "changes": changes})[:16]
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
