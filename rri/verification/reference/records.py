"""Wire layouts of the synthetic outputs archived for offline comparisons."""

import json
from struct import Struct


def output_records(probe, root):
    """Derive the complete expected file set and lengths from regenerated inputs."""
    if probe == "rk":
        return {
            # ratio, dt, rejected, endpoint rule, next dt, elapsed time
            "fortran-control.bin": (Struct("<ddii2d"),) * 9,
            # six sets of raw and clipped volumes, then signed error
            "fortran-stages.bin": (Struct("<6d"),) * 6 + (Struct("<3d"),),
        }
    if probe != "surface":
        raise ValueError(f"Unsupported probe: {probe}")
    records = {}
    for name, setup in json.loads((root / "surface-fixtures.json").read_text()).items():
        header = Struct("<ii")
        n, count = header.unpack_from((root / name / "surface-input.bin").read_bytes())
        if n not in (2, 4) or count != len(setup["states"]) or count <= 0:
            raise ValueError(f"Invalid surface dimensions for {name}")
        # Cell count, neighbour limit, area, coordinates and routing indices.
        geometry = Struct(f"<iid{8*n}i")
        # Two inputs, level, net rate, four edge rates and three infiltration outputs.
        records[f"{name}/surface-output.bin"] = (geometry,) + (Struct(f"<{11*n}d"),) * count
    return records
