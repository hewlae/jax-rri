"""Generate a reproducible CUI basin from a versioned scenario name."""

import hashlib
import re

from ..cases.synthetic import SyntheticBasin

GENERATOR_VERSION = 1
_PREFIX = f"synthetic-random-v{GENERATOR_VERSION}"
_UINT32_MAX = 2**32 - 1
_DECIMAL_UINT32 = r"(0|[1-9][0-9]{0,9})"
_NAME = re.compile(rf"{_PREFIX}-{_DECIMAL_UINT32}-{_DECIMAL_UINT32}")


def random_name(seed: int, index: int) -> str:
    """Return the canonical name for a v1 seed and specimen index."""
    for label, value in (("seed", seed), ("index", index)):
        if type(value) is not int or not 0 <= value <= _UINT32_MAX:
            raise ValueError(f"Random basin {label} must be an integer in [0, {_UINT32_MAX}]")
    return f"{_PREFIX}-{seed}-{index}"


def random_basin(name: str) -> SyntheticBasin | None:
    """Resolve a canonical random name, or return None for another scenario."""
    match = _NAME.fullmatch(name)
    if match is None or any(int(value) > _UINT32_MAX for value in match.groups()):
        return None

    def draw(field, low, high):
        # Independent draws from a small inclusive integer range. Hash the
        # generator version with the field so a case needs no global RNG state.
        digest = hashlib.sha256(f"{name}/{field}".encode("ascii")).digest()
        return low + int.from_bytes(digest, "big") % (high - low + 1)

    # Compute in upstream-to-downstream order, then mirror the whole grid
    # for a westward channel. A headwater hillside cell always drains to the
    # first reach, so the CUI threshold (>1) selects all four river cells.
    west = draw("westward", 0, 1)
    diagonal = draw("diagonal-hillslope", 0, 1)
    north_targets = (0, 1 + diagonal, 2, 3)
    southward = (4, (8 if west else 2) if diagonal else 4, 4, 4)
    downstream = 16 if west else 1
    river_direction = (downstream, downstream, downstream, 0)

    river_elevations_cm = [0, 0, 0, 1000]
    for col in (2, 1, 0):
        river_elevations_cm[col] = river_elevations_cm[col + 1] + draw(f"river-drop-{col}", 4, 16)
    hillslope_elevations_cm = tuple(
        river_elevations_cm[target] + draw(f"hillslope-drop-{col}", 4, 15)
        for col, target in enumerate(north_targets)
    )
    def grid(north, south):
        return tuple(tuple(reversed(row)) if west else tuple(row) for row in (north, south))

    bank_mm = draw("bank-depth", 100, 140)
    slope_initial_mm = [draw(f"slope-depth-{cell}", 6, 18) for cell in range(7)]
    infiltration_mm = [draw(f"infiltration-{cell}", 1, 4) for cell in range(7)]
    river_initial_mm = (
        bank_mm + draw("river-depth-upstream", 3, 18),
        bank_mm + draw("river-depth-middle", -10, 10),
        bank_mm - draw("river-depth-downstream", 3, 18),
        0,
    )

    return SyntheticBasin(
        elevation=grid(
            [height / 100 for height in hillslope_elevations_cm],
            [height / 100 for height in river_elevations_cm],
        ),
        direction=grid(southward, river_direction),
        slope_initial=grid(
            [depth / 1000 for depth in slope_initial_mm[:4]],
            [depth / 1000 for depth in slope_initial_mm[4:]] + [0],
        ),
        river_initial=grid((0, 0, 0, 0), [depth / 1000 for depth in river_initial_mm]),
        infiltration_initial=grid(
            [depth / 1000 for depth in infiltration_mm[:4]],
            [depth / 1000 for depth in infiltration_mm[4:]] + [0],
        ),
        rain_mmh=(draw("rain-early", 6, 15), draw("rain-late", 1, 5), 0),
        gauge_cells=((2, 4 if west else 1), (2, 2 if west else 3)),
        river_n=draw("river-roughness", 30, 45) / 1000,
        conductivity_mps=draw("conductivity", 20, 50) / 100_000_000,
        bank_m=bank_mm / 1000,
    )
