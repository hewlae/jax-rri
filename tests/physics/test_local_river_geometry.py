"""River geometry and storage regressions on self-authored 2-by-4 grids.

The original RRI Model Program copyright belongs to the Public Works
Research Institute (ICHARM). Geographic reference values were recorded
during initialization by RRI-CUI 1.4.2.7 modified for diagnostic output
(ifx 2025.3.2, -O3 -qopenmp, linux/amd64, one OpenMP thread).
Retain this attribution and provenance when redistributing the results.
The reference results are outside the scope of Apache-2.0.
RRI terms: https://www.pwri.go.jp/icharm/research/rri/rri_contract_j.html
"""

from math import sqrt

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rri.domain import grid_spacing, load_case
from rri.runtime import configure_jax
from rri.solver import river_volume


# Allow a few last-place differences across compilers and math libraries.
GEOMETRY_ULPS = 4
EQUATORIAL_GRID = ("23 22 19 25\n22 21 17 16", "1 2 5 1\n1 4 7 8", "1 4 4 8\n1 128 1 0")
MIDLATITUDE_GRID = ("44 48 49 42\n43 41 40 37", "1 2 1 1\n4 5 7 8", "4 8 16 8\n1 1 1 0")


def _load_grid_case(root, origin, cellsize, grids, *, projected=False):
    x, y = origin
    (root / "out").mkdir()
    header = dict(ncols=4, nrows=2, xllcorner=x, yllcorner=y, cellsize=cellsize, NODATA_value=-9999)
    names = ("elevation.asc", "accumulation.asc", "direction.asc")
    for name, data in zip(names, grids, strict=True):
        (root / name).write_text("".join(f"{k} {v}\n" for k, v in header.items()) + data + "\n")
    (root / "rain.txt").write_text("0 1 1\n0\n3600 1 1\n0\n")

    records = {
        1: "RRI_Input_Format_Ver1_4_2",
        3: "rain.txt", 4: names[0], 5: names[1], 6: names[2],
        8: int(projected),
        10: 1, 11: 300, 12: 30, 13: 4,
        14: x, 15: y, 16: f"{4 * cellsize} {4 * cellsize}",
        18: 0.035, 19: 1, 21: 0.06,
        38: 1, 39: 2 if projected else 7.3, 40: 0 if projected else 0.41,
        41: 0.63, 42: 0.27, 44: 8,
        51: "0 0 0 0", 57: "0 0", 61: "0 0", 78: "0 0",
        87: "1 1 0 1 0 0 0 0 1 1", 88: "out/hs_", 89: "out/hr_",
        91: "out/qr_", 96: "out/gampt_ff_", 97: "out/storage.dat",
    }
    (root / "RRI_Input.txt").write_text("".join(f"{records.get(line, 0)}\n" for line in range(1, 101)))
    return load_case(root).graph, header


@pytest.fixture(params=[
    pytest.param((
        (27.123, -0.75), 0.0037, EQUATORIAL_GRID,
        (411.8474093124552, 409.12551747999436, 168497.2844577533),
        (2, 3, 1, 4),
        (4.673564597430353, 6.804616491738549, 6.2096989818693835, 7.811171047673876),
        (409.12551747999436, 409.12551747999436, 580.5187142639367, 411.8474093124552),
        (0.011385491851105664, 0.0165770482041022, 0.015127741509075525,
         0.01902916338415043, 0.02010001554242761),
        (0.4696763938815184, 0.6015095615788093, 0.5663394722239037, 0.6587143201313486, 0.682896568737837),
        (21.530323606118483, 18.39849043842119, 20.433660527776098, 16.34128567986865, 15.317103431262163),
    ), id="equatorial"),
    pytest.param((
        (-103.21, 45.37), 0.0083, MIDLATITUDE_GRID,
        (650.1079882845801, 922.4551144824125, 599695.4387589832),
        (1, 2, 3, 4),
        (7.864964452195029, 10.450066696004875, 11.45123079025576, 13.145123243561962),
        (1128.5228551811365, 650.1079882845801, 650.1079882845801, 650.1079882845801),
        (0.01015620342941075, 0.013494403421736407, 0.014787228871773368,
         0.016974589850693004, 0.01792982239615659),
        (0.6616981944531823, 0.7978808624404901, 0.8474298389870287, 0.9280221062192077, 0.962090989495398),
        (47.33830180554682, 42.20211913755951, 40.152570161012974, 39.07197789378079, 36.0379090105046),
    ), id="midlatitude"),
])
def geographic_case(request, tmp_path):
    origin, cellsize, grids, *reference = request.param
    return (*_load_grid_case(tmp_path, origin, cellsize, grids), *reference)


def test_loaded_geographic_geometry_matches_ifx(geographic_case):
    configure_jax()
    graph, header, spacing_area, targets, widths, distances, ratios, banks, beds = geographic_case
    edges = graph.river
    np.testing.assert_array_equal(edges.source, [0, 1, 2, 3])
    np.testing.assert_array_equal(edges.target, targets)
    dx, dy = grid_spacing(header, utm=0)
    np.testing.assert_array_max_ulp([dx, dy, graph.area], spacing_area, maxulp=GEOMETRY_ULPS)
    np.testing.assert_array_max_ulp(edges.width, widths, maxulp=GEOMETRY_ULPS)
    np.testing.assert_array_max_ulp(edges.distance, distances, maxulp=GEOMETRY_ULPS)

    np.testing.assert_array_max_ulp(graph.bank_depth, banks, maxulp=GEOMETRY_ULPS)
    bed = graph.elevation[graph.river_cell] - graph.bank_depth
    np.testing.assert_array_max_ulp(bed, beds, maxulp=GEOMETRY_ULPS)

    # Check the ratio through the conversion at unit depth.
    ratio = river_volume(np.ones(5), graph) / graph.area
    np.testing.assert_array_max_ulp(ratio, ratios, maxulp=GEOMETRY_ULPS)
    # Reconstruct reference volumes from the observed ratios and grid area.
    depth = np.arange(1, 6) / 2
    reference_volume = (spacing_area[2] * np.asarray(ratios)) * depth
    np.testing.assert_array_max_ulp(river_volume(depth, graph), reference_volume, maxulp=GEOMETRY_ULPS)


def test_loaded_projected_geometry_matches_simple_rectangular_channel(tmp_path):
    configure_jax()
    graph, _ = _load_grid_case(tmp_path, (0, 0), 10, MIDLATITUDE_GRID, projected=True)
    assert graph.area == 100
    np.testing.assert_array_equal(graph.river.width, [2, 2, 2, 2])
    np.testing.assert_array_max_ulp(graph.river.distance, [10 * sqrt(2), 10, 10, 10], maxulp=1)
    np.testing.assert_array_equal(river_volume(np.full(5, 3.0), graph), [60] * 5)


def test_jitted_loaded_and_supplied_storage_areas(tmp_path):
    from rri.domain import CuiGraph, Graph
    from rri.solver import river_depth, river_storage_area

    configure_jax()
    loaded, _ = _load_grid_case(tmp_path, (0, 0), 10, MIDLATITUDE_GRID, projected=True)
    loaded = loaded._replace(river_area=np.full(5, 123.456))
    assert isinstance(loaded, CuiGraph)
    supplied = Graph(*loaded)
    effective = loaded.area * (loaded.river_area * (1 / loaded.area))
    assert np.any(effective != loaded.river_area)

    @jax.jit
    def convert(graph, volume):
        return river_storage_area(graph), river_depth(volume, graph)

    for graph, expected in ((loaded, effective), (supplied, supplied.river_area)):
        area, depth = convert(graph, jnp.ones(5))
        np.testing.assert_array_equal(area, expected)
        np.testing.assert_array_equal(depth, 1 / expected)


def test_loaded_river_volume_area_derivative_at_unit_depth(geographic_case):
    configure_jax()
    graph, *_ = geographic_case
    area = jnp.asarray(graph.river_area)
    unit_depth = jnp.ones_like(area)

    def volume(river_area):
        return river_volume(unit_depth, graph._replace(river_area=river_area))

    _, derivative = jax.jvp(volume, (area,), (unit_depth,))
    np.testing.assert_array_max_ulp(derivative, unit_depth, maxulp=2)
