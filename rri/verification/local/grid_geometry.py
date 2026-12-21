"""G02 structured-grid initialization and first river-volume conversion."""

import shutil

import numpy as np

from rri.casefiles import Control, inventory, load_grid, sha256_file

from .coupling_support import differences, read

TRIALS = {"projected-wet": (1, True), "geographic-wet": (0, True), "geographic-dry": (0, False)}
TOPOLOGY = (
    (0, 0, -100, 11, 1),   # Inactive even though its accumulation exceeds the threshold.
    (0, 1, -99.5, 9, 1),
    (0, 2, 11, 10, 4),
    (1, 2, 10, 11, 2),     # First river cell above the threshold; a diagonal edge.
    (2, 3, 9, 12, 4),
    (3, 3, 8, 13, 0),      # Explicit river outlet.
    (2, 0, 7, 11, 1),
    (2, 1, 6, 12, 1),     # Promoted outlet at an inactive downstream cell.
    (0, 4, 12, 11, 1),    # Promoted outlet at the grid edge.
    (3, 0, 5, 10, -1),    # Explicit slope-only outlet.
    (4, 0, 4, 14, -1),    # Explicit river outlet with the alternative D8 code.
)

OBSERVE = """
 open(newunit=grid_dump,file='grid-output.bin',access='stream',form='unformatted',status='new')
 write(grid_dump) ny, nx, slo_count, riv_count, utm
 if(utm.eq.0) then
  write(grid_dump) d1, d2, d3, d4
 else
  write(grid_dump) dx * nx, dx * nx, dy * ny, dy * ny
 endif
 write(grid_dump) dx, dy, area, length, sinit, ss, sr, si, sg
 write(grid_dump) domain, dir, riv, slo_ij2idx, riv_ij2idx
 write(grid_dump) slo_idx2i, slo_idx2j, domain_slo_idx
 write(grid_dump) riv_idx2i, riv_idx2j, down_riv_idx, domain_riv_idx, dif_riv_idx
 write(grid_dump) (hs(slo_idx2i(k),slo_idx2j(k)), k=1,slo_count)
 write(grid_dump) (gampt_ff(slo_idx2i(k),slo_idx2j(k)), k=1,slo_count)
 write(grid_dump) width_idx, depth_idx, height_idx, len_riv_idx, area_ratio_idx, zb_riv_idx, hr_idx, vr_idx
 do k = 1,riv_count
  if(down_riv_idx(k).ne.k) then
   write(grid_dump) dis_riv_idx(k)
  else
   write(grid_dump) 0.d0
  endif
 enddo
 close(grid_dump)
 stop

"""


def fixture(template, work, utm, wet):
    shutil.copytree(template, work)
    control = Control(work)
    header, base = load_grid(control.file(4))
    if not utm:
        header.update(xllcorner=110.71, yllcorner=-7.41, cellsize=1 / 240)
    for line, value in {8: utm, 14: header["xllcorner"], 15: header["yllcorner"],
                        10: 1, 11: 1, 12: 1, 13: 4, 43: 0.06,
                        16: (header["cellsize"],) * 2, 25: 1e-6, 38: 10, 44: 12,
                        51: (int(wet), int(wet), 0, int(wet)), 99: 0}.items():
        control.set(line, *(value if isinstance(value, tuple) else (value,)))
    layers = np.full((3, *base.shape), -9999)
    depths = np.full((3, *base.shape), 9.0)  # Inactive input values must have no effect.
    for i, (row, col, elevation, accumulation, direction) in enumerate(TOPOLOGY):
        layers[:, row, col] = elevation, accumulation, direction
        depths[:, row, col] = (-0.125 if i == 2 else i / 16,
                               -0.25 if i == 3 else i / 32,
                               -0.25 if i == 1 else i / 128)
    for line, values in zip((4, 5, 6), layers, strict=True):
        with control.file(line).open("w") as stream:
            for name, value in header.items():
                stream.write(f"{name} {value:.17g}\n")
            np.savetxt(stream, values, fmt="%.17g" if line == 4 else "%d")
    # Define zero rain on the same grid for the whole scheduled window.
    with control.file(3).open("w") as stream:
        for time in (0, int(control.scalar(10)) * 3600):
            stream.write(f"{time} {base.shape[1]} {base.shape[0]}\n")
            np.savetxt(stream, np.zeros_like(base), fmt="%d")
    for line, name, values in zip((52, 53, 55), ("slope", "river", "infiltration"), depths, strict=True):
        control.set(line, f"./init/grid-{name}.txt")
        control.file(line).parent.mkdir(exist_ok=True)
        np.savetxt(control.file(line), values, fmt="%.17g")
    control.save()
    (work / "out").mkdir()
    return inventory(work)


def fortran_values(path, shape):
    with path.open("rb") as stream:
        ny, nx, ns, nr, utm = read(stream, 5, "<i4")
        if (ny, nx, ns, nr) != shape:
            raise ValueError(f"Unexpected grid dimensions or packed counts in {path}")
        values = {"utm": utm, "sides": read(stream, 4), "geometry": read(stream, 4), "storage": read(stream, 5)}
        for name in ("domain", "direction", "river_mask_unpacked", "slope_map", "river_map"):
            values[name] = read(stream, ny * nx, "<i4").reshape((ny, nx), order="F")
        for prefix, count in (("slope", ns), ("river", nr)):
            values[prefix + "_cells"] = read(stream, 2 * count, "<i4").reshape(2, count).T
            if prefix == "river":
                values["river_downstream"] = read(stream, count, "<i4")
            values[prefix + "_packed_domain"] = read(stream, count, "<i4")
        values["river_diffusion"] = read(stream, nr, "<i4")
        for name, count in (("hs", ns), ("ff", ns), *((key, nr) for key in (
                "width", "bank_depth", "levee", "length", "ratio", "bed", "hr", "vr", "distance"))):
            values[name] = read(stream, count)
        if stream.read(1):
            raise ValueError(f"Unexpected trailing data in {path}")
    return values


def hubeny_fortran_order(x1, y1, x2, y2):
    """Diagnostic control using the source's arithmetic grouping in NumPy."""
    x1, y1, x2, y2 = np.array([x1, y1, x2, y2]) * 3.1415926535897 / 180
    midpoint = (y1 + y2) / 2
    a, b = 6378137.0, 6356752.314
    eccentricity = np.sqrt((a ** 2 - b ** 2) / a ** 2)
    w = np.sqrt(1 - eccentricity ** 2 * np.sin(midpoint) ** 2)
    n = a / w
    m = a * (1 - eccentricity ** 2) / w ** 3
    return np.sqrt(((y1 - y2) * m) ** 2 + ((x1 - x2) * n * np.cos(midpoint)) ** 2)


def compare_trial(work, inputs):
    if any(sha256_file(work / name) != expected for name, expected in inputs.items()):
        raise ValueError(f"Input changed in {work}")
    probe = work / "grid-output.bin"
    from rri.domain import grid_spacing, hubeny, load_case, river_dimensions
    from rri.solver import initial_state, river_area_ratio, river_volume

    case = load_case(work)
    graph = case.graph
    native = fortran_values(probe, (*case.shape, graph.elevation.size, graph.river_cell.size))
    state = initial_state(graph, case.initial)
    control = Control(work)
    header, _ = load_grid(control.file(4))
    accumulation = load_grid(control.file(5))[1]
    direction = load_grid(control.file(6))[1]
    utm = control.scalar(8)
    dx, dy = grid_spacing(header, utm)
    fdx, fdy, farea, _ = native["geometry"]
    rows, cols = np.nonzero(case.slope_index >= 0)
    slope_cells = np.column_stack((rows, cols)) + 1
    river_cells = slope_cells[graph.river_cell]
    river_acc = accumulation[rows, cols][graph.river_cell]
    active = case.slope_index >= 0
    river_map = np.zeros_like(case.slope_index)
    river_map[tuple((river_cells - 1).T)] = np.arange(1, len(river_cells) + 1)
    domain = np.zeros_like(case.slope_index)
    domain[active] = np.where(graph.slope_outlet, 2, 1)
    fixed_direction = direction.copy()
    fixed_direction[active] = np.where(graph.slope_outlet & (direction[active] > 0), 0, direction[active])
    packed_river_domain = np.where(np.isin(direction[tuple((river_cells - 1).T)], (0, -1)), 2, 1)
    downstream = np.arange(1, len(river_cells) + 1)
    downstream[graph.river.source] = graph.river.target + 1
    promoted = river_cells[graph.river_outlet & (packed_river_domain == 1)]
    discrete = {
        "coordinate_mode": native["utm"] == utm,
        "domain": np.array_equal(domain, native["domain"]),
        "updated_direction": np.array_equal(fixed_direction, native["direction"]),
        "slope_index": np.array_equal(case.slope_index + 1, native["slope_map"]),
        "river_index": np.array_equal(river_map, native["river_map"]),
        "slope_order": np.array_equal(slope_cells, native["slope_cells"]),
        "slope_outlet_flags": np.array_equal(domain[active], native["slope_packed_domain"]),
        "river_order": np.array_equal(river_cells, native["river_cells"]),
        "river_downstream": np.array_equal(downstream, native["river_downstream"]),
        "fortran_river_flag_snapshot_precedes_promotion": np.array_equal(packed_river_domain, native["river_packed_domain"]),
        "threshold_triplet_exercised": all(np.any(accumulation[active] == n) for n in (9, 10, 11)),
        "two_outlet_promotions_exercised": len(promoted) == 2,
    }

    # Only routed sources retain their widths in the graph. Recompute outlets.
    width, _ = river_dimensions(control, river_acc, graph.area)
    width[graph.river.source] = graph.river.width
    computed = {
        "geometry": np.array([dx, dy, graph.area, np.sqrt(graph.area)]),
        "hs": case.initial.slope, "hr": case.initial.river, "ff": case.initial.infiltration,
        "vr": river_volume(state.hr, graph), "storage": np.array([state.initial_storage,
            graph.area * case.initial.slope.sum(), np.sum(river_volume(state.hr, graph)),
            graph.area * case.initial.infiltration.sum(), 0.0]),
        "width": width, "bank_depth": graph.bank_depth, "levee": graph.levee,
        "length": graph.reach_length, "ratio": river_area_ratio(graph),
        "bed": graph.elevation[graph.river_cell] - graph.bank_depth,
        "distance": np.zeros(len(river_cells)),
    }
    links = graph.river.source != graph.river.target
    computed["distance"][graph.river.source[links]] = graph.river.distance[links]
    x, y, cell = (header[k] for k in ("xllcorner", "yllcorner", "cellsize"))
    ny, nx = case.shape
    east, north = x + nx * cell, y + ny * cell
    sides = ((x, y, east, y), (x, north, east, north), (x, y, x, north), (east, y, east, north))
    computed["sides"] = np.array([nx * cell, nx * cell, ny * cell, ny * cell] if utm else
                                 [hubeny(*points) for points in sides])
    probes = {}
    if not utm:
        probes["sides"] = np.array([hubeny_fortran_order(*points) for points in sides])
    geom_controls = {}
    for variant, catchment in {
        "shared_dx_dy_production_grouping": river_acc * (farea * 1e-6),
        "shared_dx_dy_fortran_grouping": river_acc * fdx * fdy * 1e-6,
    }.items():
        geom_controls[variant] = {
            key: control.scalar(line) * catchment ** control.scalar(line + 1)
            for key, line in (("width", 39), ("bank_depth", 41))
        }
    for variant, volume in {
        "shared_width_length": case.initial.river * (native["width"] * native["length"]),
        "shared_area_ratio_combined": case.initial.river * (farea * native["ratio"]),
        "shared_area_ratio_fortran_grouping": (case.initial.river * farea) * native["ratio"],
    }.items():
        geom_controls[variant] = {"vr": volume}
    metrics = {key: differences(value, native[key], slope_cells if key in ("hs", "ff") else
                                river_cells if key not in ("sides", "geometry", "storage") else None)
               for key, value in computed.items()}
    diagnostics = {name: {key: differences(value, native[key]) for key, value in values.items()}
                   for name, values in geom_controls.items()}
    if probes:
        diagnostics["hubeny_fortran_order"] = {"sides": differences(probes["sides"], native["sides"])}
    checks = dict(discrete)
    checks.update({key + "_bits": metrics[key]["different_bits"] == 0 for key in ("hs", "hr", "ff")})
    checks.update({key + "_within_tolerance": bool(np.allclose(value, native[key], rtol=2e-12, atol=1e-12))
                   for key, value in computed.items() if key not in ("hs", "hr", "ff")})
    summary = {"checks": checks, "native_stream_sha256": sha256_file(probe), "slope_cells": len(slope_cells),
               "river_cells": len(river_cells), "promoted_outlets_1based": promoted.tolist(),
               "threshold_9_10_11_river_counts": [int(np.count_nonzero(river_acc == n)) for n in (9, 10, 11)],
               "measured": metrics, "diagnostic_controls": diagnostics}
    arrays = {**{f"fortran_{k}": v for k, v in native.items()}, **{f"jax_{k}": v for k, v in computed.items()},
              **{f"control_{k}": v for k, v in probes.items()}, "input_accumulation": accumulation,
              "input_direction": direction, "jax_domain": domain, "jax_river_map": river_map}
    arrays.update({f"control_{name}_{key}": value for name, data in geom_controls.items()
                   for key, value in data.items()})
    return summary, arrays
