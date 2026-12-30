"""Public input and grid contracts on a generated basin."""

from dataclasses import replace

import numpy as np
import pytest

from rri.domain import load_case
from rri.research import prepare
from rri.verification.cases.synthetic import write_coupled_basin


def aligned_array(value):
    """Use a host buffer suitable for zero-copy transfer on CPU."""
    source = np.asarray(value, dtype=np.float64)
    buffer = np.empty(source.size + 16, dtype=np.float64)
    offset = (-buffer.ctypes.data % 128) // buffer.itemsize
    result = buffer[offset:offset + source.size].reshape(source.shape)
    result[...] = source
    assert result.ctypes.data % 128 == 0
    return result


@pytest.fixture
def case(tmp_path):
    control = write_coupled_basin(tmp_path)
    return load_case(control.parent)


def test_grid_order_and_preparation_ownership(case):
    locations = {"new": [2, 3], "upstream": [2, 1]}
    model = prepare(case, gauges=locations)
    named = prepare(case, gauges=["downstream", "upstream"])
    assert model.gauge_names == ("new", "upstream")
    np.testing.assert_array_equal(model.slope_cells, [
        [1, 1], [1, 2], [1, 3], [1, 4], [2, 1], [2, 2], [2, 3], [2, 4],
    ])
    np.testing.assert_array_equal(model.river_cells, [[2, 1], [2, 2], [2, 3], [2, 4]])
    np.testing.assert_array_equal(model.d8_downstream, [4, 5, 6, 7, 5, 6, 7, -1])
    np.testing.assert_array_equal(model.river_outlet, [False, False, False, True])
    expected_area = np.asarray(model.river_storage_area).copy()
    np.testing.assert_allclose(expected_area, case.graph.river_area)
    expected_rain = np.asarray(model.rain).copy()
    expected_depth = np.asarray(model.river_depth).copy()
    locations["new"][0] = 1
    case.graph.river_cell[:] = 0
    case.graph.river_area[:] = 0
    case.forcing.rain[:] = 0
    case.initial.river[:] = 0
    # Returned values may be immutable or independently writable.
    for attribute in ("river_storage_area", "rain", "river_depth", "river_cells"):
        value = getattr(model, attribute)
        try:
            value[...] = 0
        except (TypeError, ValueError):
            pass
    np.testing.assert_array_equal(model.river_cells, [[2, 1], [2, 2], [2, 3], [2, 4]])
    np.testing.assert_array_equal(model.river_storage_area, expected_area)
    np.testing.assert_array_equal(model.rain, expected_rain)
    np.testing.assert_array_equal(model.river_depth, expected_depth)
    actual = model.run(model.start(), 1)
    reference = named.run(named.start(), 1)
    actual.check()
    reference.check()
    np.testing.assert_allclose(actual.stage, reference.stage)
    np.testing.assert_allclose(actual.discharge, reference.discharge)


def test_d8_uses_active_indices_and_detects_missing_links(tmp_path):
    control = write_coupled_basin(tmp_path)
    # Two cells drain to an inactive cell and beyond the grid, respectively.
    for name, first_row in (("elevation.asc", "-9999 10.12 10.06 10.00"),
                            ("direction.asc", "4 16 64 4")):
        path = tmp_path / name
        lines = path.read_text().splitlines()
        lines[6] = first_row
        path.write_text("\n".join(lines) + "\n")
    model = prepare(control)
    np.testing.assert_array_equal(model.slope_cells[0], [1, 2])
    np.testing.assert_array_equal(model.d8_downstream, [-1, -1, 6, 4, 5, 6, -1])
    with pytest.raises(ValueError, match="D8"):
        _ = prepare(replace(load_case(tmp_path), d8_downstream=None)).d8_downstream


def test_grid_location_without_a_gauge_file(tmp_path):
    control = write_coupled_basin(tmp_path)
    lines = control.read_text().splitlines()
    lines[98:] = ["0", "absent.txt"]
    control.write_text("\n".join(lines) + "\n")
    assert prepare(control, gauges={"site": (2, 2)}).gauge_names == ("site",)
    with pytest.raises(ValueError, match="gauge names"):
        prepare(control)


def test_explicit_gauge_validation(case):
    assert prepare(case, gauges="downstream").gauge_names == ("downstream",)
    assert prepare(case, gauges={"upstream": (2, 1)}).gauge_names == ("upstream",)
    for locations in (
        {"upstream": (2, 2)},             # Conflicts with the input file.
        {"a": (2, 2), "b": (2, 2)},      # Duplicate location.
        {"a": (0, 1)}, {"a": (3, 1)}, {"a": (1, 5)},
        {"a": (2, 4)},                   # Outlet.
        {"a": (1, 1)},                   # Nonriver cell.
        {"a": (2.0, 1)}, {"a": (True, 1)}, {"a": (2,)}, {"a": "2,1"},
    ):
        with pytest.raises(ValueError):
            prepare(case, gauges=locations)


def test_restart_input_contract_and_failure_propagation(case):
    model = prepare(case, limit=16)
    other = prepare(case, limit=16)
    factor = aligned_array(np.ones(len(model.slope_cells)))
    rain = aligned_array(model.rain)
    depth = aligned_array(model.river_depth)
    start = model.start(slope_factor=factor, rain=rain, river_depth=depth, river_dt=30)
    factor[:] = -1
    rain[:] = -1
    depth[:] = -1
    np.testing.assert_array_equal(start.slope_factor, np.ones(len(factor)))
    np.testing.assert_array_equal(start.rain, model.rain)
    np.testing.assert_array_equal(start.river_depth, model.river_depth)
    start.check()
    with pytest.raises(ArithmeticError, match="Nonfinite"):
        start.check(np.nan)
    end = model.run(start, 1).end
    assert end.ok
    for initialize in (model.start, lambda **kw: model.start_from(end, **kw)):
        for bad in ([1.0], np.ones((len(factor), 1)), 1j, True):
            with pytest.raises((TypeError, ValueError), match="slope_factor"):
                initialize(slope_factor=bad)
        for bad in (0, -1, np.nan, np.inf):
            assert not initialize(slope_factor=bad).ok
        for bad in (0, -1, 1.5, True, np.int64(30)):
            with pytest.raises(ValueError, match="river_dt"):
                initialize(river_dt=bad)
        with pytest.raises(ValueError, match="rain"):
            initialize(rain=[1.0])
        with pytest.raises(ValueError, match="river_depth"):
            initialize(river_depth=[1.0])
        assert not initialize(rain=-model.rain).ok
        assert not initialize(river_depth=-model.river_depth).ok

    for operation in (
        lambda: model.start_from(other.start()),
        lambda: model.adjust_river_depth(other.start(), river_depth=model.river_depth),
        lambda: model.start_from(replace(end, next_step=-1)),
        lambda: model.adjust_river_depth(replace(end, next_step=-1), river_depth=model.river_depth),
    ):
        with pytest.raises(ValueError):
            operation()

    with pytest.raises(ValueError, match="river_depth"):
        model.adjust_river_depth(end, river_depth=[1.0])
    outlet_depth = np.array(end.state.hr)
    outlet_depth[np.asarray(model.river_outlet)] = 0.1
    for depth in (-np.ones_like(outlet_depth), outlet_depth, np.full_like(outlet_depth, np.nan)):
        invalid, delta = model.adjust_river_depth(end, river_depth=depth)
        assert not invalid.ok and np.isnan(delta)
    assert not model.start_from(end, river_depth=outlet_depth).ok

    failed = model.run(model.start(slope_factor=0), 1)
    restarted = model.start_from(failed.end, slope_factor=1)
    assert not restarted.ok
    with pytest.raises(ArithmeticError):
        restarted.check()
    assert not model.run(restarted, 2).end.ok
    with pytest.raises(ArithmeticError):
        model.run(restarted, 2).check()
