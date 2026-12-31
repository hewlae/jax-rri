"""Map CUI grids to static graphs and active-cell parameter arrays."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from .casefiles import LAND_FIELDS, load_grid, rain_frames, schedule, validate_case

# RRI-CUI divides by 3600 and 1000. Multiplying by this binary64 factor
# matches the saved rainfall values from the reference ifx build.
MM_PER_HOUR_TO_M_PER_SECOND = 1.0 / 3_600_000.0

D8 = {0: (0, 0), -1: (0, 0), 1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1),
      16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1)}


class Edges(NamedTuple):
    source: np.ndarray
    target: np.ndarray
    distance: np.ndarray
    width: np.ndarray
    kinematic: np.ndarray


class Graph(NamedTuple):
    """Directly constructed graphs supply an effective storage area in river_area."""

    elevation: np.ndarray
    slope_outlet: np.ndarray
    slope: Edges
    river_cell: np.ndarray
    river_outlet: np.ndarray
    river: Edges
    bank_depth: np.ndarray
    levee: np.ndarray
    reach_length: np.ndarray
    river_area: np.ndarray
    area: float
    river_routing_outlet: np.ndarray | None = None


class CuiGraph(Graph):
    """Loaded graph whose river_area is the raw width × reach length."""

    __slots__ = ()


class Parameters(NamedTuple):
    slope_n: np.ndarray
    river_n: np.ndarray
    soil_depth: np.ndarray
    porosity: np.ndarray
    ksv: np.ndarray
    suction: np.ndarray
    ka: np.ndarray
    matrix_porosity: np.ndarray
    beta: np.ndarray


class Forcing(NamedTuple):
    times: np.ndarray
    rain: np.ndarray


class Initial(NamedTuple):
    slope: np.ndarray
    river: np.ndarray
    infiltration: np.ndarray


@dataclass
class Case:
    graph: Graph
    params: Parameters
    forcing: Forcing
    initial: Initial
    dt: int
    river_dt: int
    steps: int
    snapshots: np.ndarray
    shape: tuple
    slope_index: np.ndarray
    land: np.ndarray
    gauge_names: tuple
    gauge_river: np.ndarray
    # D8 destinations in active-cell order. Not the diffusive routing graph.
    d8_downstream: np.ndarray | None = None


def hubeny(x1, y1, x2, y2):
    radians = 3.1415926535897 / 180
    lat1, lat2 = y1 * radians, y2 * radians
    midpoint = (lat1 + lat2) * 0.5
    a, b = 6378137.0, 6356752.314
    eccentricity_squared = (a * a - b * b) / (a * a)
    w = np.sqrt(1 - eccentricity_squared * np.sin(midpoint) ** 2)
    east = (x1 - x2) * (a * radians) * np.cos(midpoint) / w
    north = (lat1 - lat2) * (a * (1 - eccentricity_squared)) / (w * w * w)
    return np.sqrt(east * east + north * north)


def grid_spacing(header, utm):
    size = header["cellsize"]
    if utm:
        return size, size
    x, y = header["xllcorner"], header["yllcorner"]
    nx, ny = header["ncols"], header["nrows"]
    east, north = x + nx * size, y + ny * size
    dx = (hubeny(x, y, east, y) + hubeny(x, north, east, north)) / (2 * nx)
    dy = (hubeny(x, y, x, north) + hubeny(east, y, east, north)) / (2 * ny)
    return dx, dy


def river_dimensions(control, accumulation, area):
    """Compute width and bank depth from contributing area in square kilometres."""
    catchment = accumulation * (area * 1e-6)
    return control.scalar(39) * catchment ** control.scalar(40), control.scalar(41) * catchment ** control.scalar(42)


def checked_grid(control, line, header):
    actual, values = load_grid(control.file(line))
    if header != actual:
        raise ValueError(f"Grid header mismatch in {control.file(line)}")
    return values


def load_case(root, *, input_file=None, allow_external=False, input_files=None):
    control = validate_case(root, input_file=input_file, allow_external=allow_external, input_files=input_files)
    unsupported = {
        46: "river geometry files", 57: "stage boundary", 61: "discharge boundary",
        68: "dam", 71: "diversion", 74: "evapotranspiration", 80: "river length files",
        83: "river sections", 32: "groundwater",
    }
    for line, feature in unsupported.items():
        if any(control.values(line)):
            raise ValueError(f"JAX solver does not support {feature}")
    header, elevation = load_grid(control.file(4))
    accumulation = checked_grid(control, 5, header)
    direction = checked_grid(control, 6, header)
    dx, dy = grid_spacing(header, control.scalar(8))
    area = dx * dy
    shape = elevation.shape
    active = elevation > -100
    rows, cols = np.nonzero(active)
    if not len(rows):
        raise ValueError("Empty active domain")
    directions = direction[active]
    if not np.isin(directions, tuple(D8)).all():
        raise ValueError("Invalid active-cell D8 code")
    directions = directions.astype(int)
    outlet = np.isin(directions, (0, -1))
    slope_index = np.full(shape, -1, dtype=np.int32)
    slope_index[active] = np.arange(len(rows))
    indices = np.arange(len(rows), dtype=np.int32)

    if control.scalar(65):
        land_map = checked_grid(control, 66, header)
        if not np.equal(land_map[active], np.trunc(land_map[active])).all():
            raise ValueError("Landuse classes must be integers")
        land = land_map[active].astype(int)
    else:
        land = np.ones(len(rows), dtype=int)
    nland = int(control.scalar(19))
    land = np.where((land < 1) | (land > nland), nland, land)
    values = {}
    for field, line in LAND_FIELDS.items():
        by_class = np.array(control.values(line))
        if len(by_class) != nland or not np.isfinite(by_class).all():
            raise ValueError(f"Expected {nland} finite land-use values for {field}")
        values[field] = by_class[land - 1]
    diffusion = values["diffusion"] == 1
    if np.any((values["diffusion"] != 0) & ~diffusion):
        raise ValueError("Expected land-use routing flags 0 or 1")

    def neighbor(dr, dc):
        rr, cc = rows + dr, cols + dc
        valid = (rr >= 0) & (rr < shape[0]) & (cc >= 0) & (cc < shape[1])
        found = np.full(len(rows), -1, dtype=np.int32)
        found[valid] = slope_index[rr[valid], cc[valid]]
        return found

    offsets = np.asarray([D8[d] for d in directions])
    downstream = neighbor(*offsets.T)
    diag = np.sqrt(dx * dx + dy * dy)
    dr, dc = offsets.T
    d8_distance = np.where(dr != 0, np.where(dc != 0, diag, dy), dx)
    threshold = control.scalar(38)
    river_cell = indices[(threshold > 0) & (accumulation[active] > threshold)]
    # The CUI stores river routing flags before promoting broken D8 outlets.
    river_routing_outlet = outlet[river_cell]
    outlet[river_cell] |= downstream[river_cell] < 0
    river_outlet = outlet[river_cell]
    river_index = np.full(len(rows), -1, dtype=np.int32)
    river_index[river_cell] = np.arange(len(river_cell))
    river_source = np.flatnonzero(~river_routing_outlet).astype(np.int32)
    river_source_cells = river_cell[river_source]
    target_cells = downstream[river_source_cells]
    # The missing link is redirected to its own river cell during routing.
    river_target = river_index[np.where(target_cells < 0, river_source_cells, target_cells)]
    if np.any(river_target < 0):
        raise ValueError("River reach drains into an active cell without a river")
    width, bank_depth = river_dimensions(control, accumulation[active][river_cell], area)
    levee = np.where(accumulation[active][river_cell] > control.scalar(44), control.scalar(43), 0)
    length = np.full(len(river_cell), np.sqrt(area))
    if np.any(width <= 0) or np.any(bank_depth <= 0) or np.any(levee < 0):
        raise ValueError("Invalid rectangular river geometry")
    river_area = width * length
    river = Edges(river_source, river_target, d8_distance[river_source_cells],
                  width[river_source], ~diffusion[river_source_cells])

    eight = bool(control.scalar(9))
    specs = [(0, 1, dx, dy / (1 + eight)), (1, 0, dy, dx / (1 + eight))]
    if eight:
        specs.extend([(1, 1, diag, diag / 4), (1, -1, diag, diag / 4)])
    edge_groups = []
    for dr, dc, distance, face in specs:
        target = neighbor(dr, dc)
        use = (target >= 0) & diffusion
        edge_groups.append(Edges(indices[use], target[use], np.full(use.sum(), distance),
                                 np.full(use.sum(), face), np.zeros(use.sum(), dtype=bool)))
    use = (~diffusion) & (downstream >= 0) & (downstream != indices)
    edge_groups.append(Edges(indices[use], downstream[use], d8_distance[use],
                             area / d8_distance[use], np.ones(use.sum(), dtype=bool)))
    slope = Edges(*(np.concatenate(group) for group in zip(*edge_groups, strict=True)))
    graph = CuiGraph(elevation[active], outlet, slope, river_cell, river_outlet, river,
                  bank_depth, levee, length, river_area, area, river_routing_outlet)
    params = Parameters(*(np.full(len(river_cell), control.scalar(18)) if field == "river_n"
                          else values[field] for field in Parameters._fields))
    validate_parameters(params)

    dt, steps, snapshots = schedule(control)
    rain_dx, rain_dy = control.values(16)
    cell = header["cellsize"]
    rain_col = np.trunc((header["xllcorner"] + (cols + 0.5) * cell - control.scalar(14)) / rain_dx).astype(int)
    rain_y = np.trunc((header["yllcorner"] + (shape[0] - rows - 0.5) * cell - control.scalar(15)) / rain_dy).astype(int)
    times, forcing = [], []
    for time, frame in rain_frames(control.file(3)):
        rain_row = frame.shape[0] - 1 - rain_y
        in_bounds = (rain_row >= 0) & (rain_row < frame.shape[0]) & (rain_col >= 0) & (rain_col < frame.shape[1])
        mapped = np.zeros(len(rows))
        mapped[in_bounds] = frame[rain_row[in_bounds], rain_col[in_bounds]] * MM_PER_HOUR_TO_M_PER_SECOND
        if not np.isfinite(mapped).all() or np.any(mapped < 0):
            raise ValueError(f"Invalid active-cell rainfall at {time}")
        times.append(time)
        forcing.append(mapped)
        if time >= steps * dt:
            break
    times = np.asarray(times)
    validate_rain_times(times, steps * dt)
    forcing = Forcing(times, np.asarray(forcing))

    hs_flag, hr_flag, hg_flag, ff_flag = control.values(51)
    if hg_flag:
        raise ValueError("Groundwater initialization is unsupported")

    def initial_depth(line, enabled):
        depths = np.loadtxt(control.file(line), ndmin=2) if enabled else np.zeros(shape)
        if depths.shape != shape or not np.isfinite(depths).all():
            raise ValueError(f"Invalid initial depths at line {line}")
        return np.maximum(depths[active], 0)

    hs = np.where(outlet, 0, initial_depth(52, hs_flag))
    hr = initial_depth(53, hr_flag)[river_cell]
    ff = np.where(outlet, 0, initial_depth(55, ff_flag))
    gauge_names, gauges = [], []
    if control.scalar(99):
        for line in control.file(100).read_text().splitlines():
            if not line.strip():
                continue
            name, row, col = line.split()
            row, col = int(row) - 1, int(col) - 1
            if not (0 <= row < shape[0] and 0 <= col < shape[1]) or slope_index[row, col] < 0:
                raise ValueError(f"Gauge outside active grid: {name}")
            gauge_names.append(name)
            gauges.append(river_index[slope_index[row, col]])
    river_dt = int(control.scalar(12))
    if river_dt <= 0:
        raise ValueError("Initial river step must be positive")
    return Case(graph, params, forcing, Initial(hs, hr, ff), dt, river_dt, steps,
                snapshots, shape, slope_index, land, tuple(gauge_names), np.asarray(gauges, dtype=np.int32),
                d8_downstream=np.where(outlet, -1, downstream))


def validate_rain_times(times, horizon):
    """The solver selects a frame by its ending time and must never extrapolate."""
    if (times.ndim != 1 or times.size < 2 or times.dtype.kind not in "iuf"
            or not np.isfinite(times).all() or times[0] != 0 or times[-1] < horizon
            or np.any(times[1:] <= times[:-1])):
        raise ValueError("Rainfall timestamps do not cover the simulation horizon")


def validate_parameters(p):
    for name, array in zip(p._fields, p, strict=True):
        if not np.isfinite(array).all() or np.any(array < 0):
            raise ValueError(f"Invalid value for {name}")
    if np.any(p.slope_n <= 0) or np.any(p.river_n <= 0):
        raise ValueError("Manning roughness must be positive")
    if np.any((p.soil_depth > 0) & (p.porosity <= 0)) or np.any(p.porosity > 1):
        raise ValueError("Soil porosity must be in (0, 1] for nonzero soil depth")
    if np.any((p.ksv > 0) & (p.ka > 0)):
        raise ValueError("Fortran prohibits simultaneous Green-Ampt and lateral conductivity in a cell")
    if np.any(p.matrix_porosity > p.porosity):
        raise ValueError("Matrix porosity cannot exceed porosity")
