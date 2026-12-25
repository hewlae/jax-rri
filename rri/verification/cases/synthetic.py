"""Generate a coupled synthetic basin from scratch in the CUI input format."""

from dataclasses import dataclass, replace
from decimal import Decimal
from math import isfinite
from pathlib import Path


SYNTHETIC_CASE = "synthetic-coupled"


GRID_SHAPE = (2, 4)
CELL_SIZE_M = 100
RIVER_WIDTH_M = 5
EXTERNAL_DT_S = 300
STEPS = 24
SNAPSHOT_STEPS = (6, 12, 18, 24)
GAUGE_TIMES_S = (3600, 7200)
RAIN_TIMES_S = (0, 1800, 3600, 7200)
GAUGE_NAMES = ("upstream", "downstream")

_DEPTH_ZERO = ((0, 0, 0, 0), (0, 0, 0, 0))
_OFFSETS = {1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1),
            16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1)}


Grid = tuple[tuple[float | Decimal, ...], ...]
Cell = tuple[int, int]


@dataclass(frozen=True)
class SyntheticBasin:
    elevation: Grid = ((10.18, 10.12, 10.06, 10.00), (10.12, 10.06, 10.00, 9.94))
    direction: tuple[tuple[int, ...], ...] = ((4, 4, 4, 4), (1, 1, 1, 0))
    slope_initial: Grid = ((0.016, 0.014, 0.012, Decimal("0.010")), (0.008, 0.007, 0.006, 0))
    river_initial: Grid = ((0, 0, 0, 0), (0.125, 0.115, 0.105, 0))
    infiltration_initial: Grid = ((0.002, 0.002, 0.002, 0.002), (0.002, 0.002, 0.002, 0))
    gauge_cells: tuple[Cell, ...] = ((2, 1), (2, 3))  # One-based row and column.
    rain_mmh: tuple[float, ...] = (8, 2, 0)  # Rates on the three intervals in RAIN_TIMES_S.
    diffusion: bool = False
    conductivity_mps: float = 0.0000003
    river_dt_s: int = 30
    river_n: float = 0.035
    levee_m: float = 0
    bank_m: float = 0.12
    require_wet_observations: bool = True

    @property
    def initial_storage_m3(self) -> float:
        area = CELL_SIZE_M ** 2
        return (area * sum(float(v) for grid in (self.slope_initial, self.infiltration_initial)
                           for row in grid for v in row)
                + RIVER_WIDTH_M * CELL_SIZE_M * sum(float(v) for row in self.river_initial for v in row))

    def cumulative_rain_m3(self, seconds: float) -> float:
        domain_area = GRID_SHAPE[0] * GRID_SHAPE[1] * CELL_SIZE_M ** 2
        return domain_area / 3_600_000 * sum(
            rate * max(0, min(seconds, end) - start)
            for rate, start, end in zip(self.rain_mmh, RAIN_TIMES_S[:-1], RAIN_TIMES_S[1:], strict=True)
        )


_COUPLED = SyntheticBasin()
_DRY = replace(_COUPLED, slope_initial=_DEPTH_ZERO, river_initial=_DEPTH_ZERO,
               infiltration_initial=_DEPTH_ZERO)
SYNTHETIC_BASINS = {
    SYNTHETIC_CASE: _COUPLED,
    "synthetic-confluence": replace(
        _COUPLED, direction=((1, 2, 4, 4), (1, 1, 1, 0)),
        river_initial=((0, 0.125, 0, 0), (0, 0.115, 0.105, 0)), gauge_cells=((1, 2), (2, 3)),
    ),
    "synthetic-diffusion": replace(_COUPLED, diffusion=True),
    "synthetic-dry-start": _DRY,
    "synthetic-still-dry": replace(_DRY, rain_mmh=(0, 0, 0), require_wet_observations=False),
    "synthetic-no-infiltration": replace(_COUPLED, conductivity_mps=0, infiltration_initial=_DEPTH_ZERO),
    "synthetic-levee": replace(_COUPLED, levee_m=0.01, bank_m=0.07),
    "synthetic-retry": replace(_COUPLED, river_dt_s=300,
                               river_initial=((0, 0, 0, 0), (0.35, 0.22, 0.15, 0))),
}


def _accumulation(direction):
    nr, nc = GRID_SHAPE
    counts = [[0] * nc for _ in range(nr)]
    if sum(code == 0 for row in direction for code in row) != 1:
        raise ValueError("Synthetic basin requires exactly one D8 outlet")
    for row in range(nr):
        for col in range(nc):
            seen = set()
            r, c = row, col
            while True:
                if not (0 <= r < nr and 0 <= c < nc) or (r, c) in seen:
                    raise ValueError("Synthetic D8 path leaves the grid or cycles")
                seen.add((r, c))
                counts[r][c] += 1
                code = direction[r][c]
                if code == 0:
                    break
                if type(code) is not int or code not in _OFFSETS:
                    raise ValueError(f"Invalid synthetic D8 code: {code}")
                dr, dc = _OFFSETS[code]
                r, c = r + dr, c + dc
    return counts


def _validate_basin(basin):
    grids = (basin.elevation, basin.direction, basin.slope_initial,
             basin.river_initial, basin.infiltration_initial)
    nr, nc = GRID_SHAPE
    if any(len(grid) != nr or any(len(row) != nc for row in grid) for grid in grids):
        raise ValueError("Synthetic grids must contain two rows and four columns")
    if not all(isfinite(v) and v > -100 for row in basin.elevation for v in row):
        raise ValueError("Synthetic elevation must describe eight finite active cells")
    depths = grids[2:]
    if any(not isfinite(v) or v < 0 for grid in depths for row in grid for v in row):
        raise ValueError("Synthetic initial depths must be finite and nonnegative")
    if (len(basin.rain_mmh) != len(RAIN_TIMES_S) - 1
            or any(not isfinite(rate) or rate < 0 for rate in basin.rain_mmh)):
        raise ValueError("Synthetic rain requires three finite nonnegative interval rates")
    if (type(basin.river_dt_s) is not int or not 0 < basin.river_dt_s <= EXTERNAL_DT_S
            or any(not isfinite(v) or v <= 0 for v in (basin.river_n, basin.bank_m))
            or any(not isfinite(v) or v < 0 for v in (basin.conductivity_mps, basin.levee_m))):
        raise ValueError("Invalid synthetic routing or infiltration parameters")
    accumulation = _accumulation(basin.direction)
    river = {(r + 1, c + 1) for r in range(nr) for c in range(nc) if accumulation[r][c] > 1}
    interior = {(r, c) for r, c in river if basin.direction[r - 1][c - 1] != 0}
    if (len(river) != 4 or len(basin.gauge_cells) != len(GAUGE_NAMES)
            or len(set(basin.gauge_cells)) != len(GAUGE_NAMES) or not set(basin.gauge_cells) <= interior):
        raise ValueError("Synthetic basin requires four reaches and two distinct interior river gauges")
    for r in range(nr):
        for c in range(nc):
            if ((basin.direction[r][c] == 0 and any(grid[r][c] for grid in depths))
                    or ((r + 1, c + 1) not in river and basin.river_initial[r][c])):
                raise ValueError("Synthetic initial depths must be zero at the outlet and off-channel for river depth")
    return accumulation


def _grid_text(rows):
    return "".join(" ".join(map(str, row)) + "\n" for row in rows)


def _write_grid(path, rows):
    header = (
        f"ncols {GRID_SHAPE[1]}\nnrows {GRID_SHAPE[0]}\n"
        f"xllcorner 0\nyllcorner 0\ncellsize {CELL_SIZE_M}\nNODATA_value -9999\n"
    )
    path.write_text(header + _grid_text(rows))


def write_coupled_basin(root: Path) -> Path:
    """Write the original synthetic coupled input, preserving its bytes."""
    return write_synthetic_basin(root, SYNTHETIC_BASINS[SYNTHETIC_CASE])


def write_synthetic_basin(root: Path, basin: SyntheticBasin) -> Path:
    """Validate and write one 2 x 4 basin in the CUI input format."""
    accumulation = _validate_basin(basin)
    root.mkdir(parents=True, exist_ok=True)
    _write_grid(root / "elevation.asc", basin.elevation)
    _write_grid(root / "accumulation.asc", accumulation)
    _write_grid(root / "direction.asc", basin.direction)
    for name, depths in (("slope", basin.slope_initial), ("river", basin.river_initial),
                         ("infiltration", basin.infiltration_initial)):
        (root / f"{name}-initial.txt").write_text(_grid_text(depths))
    (root / "rain.txt").write_text("".join(
        f"{time} 1 1\n{rate}\n" for time, rate in zip(RAIN_TIMES_S, (0, *basin.rain_mmh), strict=True)
    ))
    (root / "gauges.txt").write_text("".join(
        f"{name} {row} {col}\n" for name, (row, col) in zip(GAUGE_NAMES, basin.gauge_cells, strict=True)
    ))

    records = {
        1: "RRI_Input_Format_Ver1_4_2",
        3: "rain.txt",
        4: "elevation.asc",
        5: "accumulation.asc",
        6: "direction.asc",
        8: "1",  # Projected coordinates.
        10: str(STEPS * EXTERNAL_DT_S // 3600),  # Duration, hours.
        11: str(EXTERNAL_DT_S),  # External step, seconds.
        12: str(basin.river_dt_s),  # Initial river step, seconds.
        13: str(len(SNAPSHOT_STEPS)),  # Snapshots at 1800, 3600, 5400 and 7200 seconds.
        16: "400 200",  # One rain cell covers the whole basin.
        18: str(basin.river_n),  # River Manning roughness.
        19: "1",  # One land class, with kinematic routing (record 20 = 0).
        20: str(int(basin.diffusion)),
        21: "0.06",
        22: "0.4",  # Soil depth, m.
        23: "0.35",  # Effective porosity.
        25: format(Decimal(str(basin.conductivity_mps)), "f"),  # Vertical hydraulic conductivity, m/s.
        26: "0.08",  # Wetting front suction, m.
        38: "1",  # Accumulation above one cell defines a river reach.
        39: str(RIVER_WIDTH_M),  # Constant-width rectangular reaches, m.
        41: str(basin.bank_m),  # Constant bank depth, m.
        43: str(basin.levee_m),
        44: "1" if basin.levee_m else "8",  # Positive crests only along the river.
        51: "1 1 0 1",  # Initial slope, river and cumulative infiltration depths.
        52: "slope-initial.txt",
        53: "river-initial.txt",
        55: "infiltration-initial.txt",
        57: "0 0",  # Disabled water-level boundary still reads two values.
        61: "0 0",  # Disabled discharge boundary still reads two values.
        78: "0 0",  # Disabled evapotranspiration grid still reads two values.
        87: "1 1 0 1 0 0 0 0 1 1",  # Text grids and storage.
        88: "out/hs_",
        89: "out/hr_",
        91: "out/qr_",
        96: "out/gampt_ff_",
        97: "out/storage.dat",
        99: "1",
        100: "gauges.txt",
    }
    control = root / "RRI_Input.txt"
    control.write_text("".join(f"{records.get(line, '0')}\n" for line in range(1, 101)))
    return control
