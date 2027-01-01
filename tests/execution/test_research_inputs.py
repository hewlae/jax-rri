"""Public input and grid contracts on a generated basin."""

from dataclasses import replace

import numpy as np
import pytest

from rri.domain import load_case
from rri.research import prepare
from rri.runtime import configure_jax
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


@pytest.fixture(autouse=True)
def cpu_x64():
    configure_jax()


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
    expected_rain = np.asarray(model.default_inputs.rain).copy()
    expected_depth = np.asarray(model.initial_river_depth).copy()
    locations["new"][0] = 1
    case.graph.river_cell[:] = 0
    case.graph.river_area[:] = 0
    case.forcing.rain[:] = 0
    case.initial.river[:] = 0
    # Returned values may be immutable or independently writable.
    for value in (model.river_storage_area, model.default_inputs.rain, model.initial_river_depth, model.river_cells):
        try:
            value[...] = 0
        except (TypeError, ValueError):
            pass
    np.testing.assert_array_equal(model.river_cells, [[2, 1], [2, 2], [2, 3], [2, 4]])
    np.testing.assert_array_equal(model.river_storage_area, expected_area)
    np.testing.assert_array_equal(model.default_inputs.rain, expected_rain)
    np.testing.assert_array_equal(model.initial_river_depth, expected_depth)
    np.testing.assert_array_equal(model.gauge_cells, [[2, 3], [2, 1]])
    actual = model.run(model.start(), model.default_inputs, steps=1)
    reference = named.run(named.start(), named.default_inputs, steps=1)
    actual.check()
    reference.check()
    np.testing.assert_allclose(actual.gauge_depth, reference.gauge_depth)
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

    for threshold in ("1", "0"):
        lines[37] = threshold
        control.write_text("\n".join(lines) + "\n")
        m = prepare(control, gauges=(), limit=16)
        result = m.run(m.start(), m.default_inputs, steps=2)
        result.check()
        assert m.gauge_names == () and m.gauge_cells.shape == (0, 2)
        assert result.gauge_depth.shape == result.discharge.shape == (2, 0)
        assert result.end.river_depth.shape == ((4,) if threshold == "1" else (0,))
        assert result.end.max_river_attempts == (10 if threshold == "1" else 0)
        assert result.end.max_slope_attempts == 1
        assert result.end.slope_depth.shape == (8,)
        assert result.balance.storage.shape == (2,)


def test_edited_case_respects_rain_clock_and_processes(case):
    forcing = case.forcing
    with pytest.raises(ValueError, match="Rainfall timestamps"):
        prepare(replace(case, steps=case.steps + 1))
    for times in ([1, 1800, 3600, 7200], [0, 1800, 1800, 7200], [0, np.nan, 3600, 7200]):
        with pytest.raises(ValueError, match="Rainfall timestamps"):
            prepare(replace(case, forcing=forcing._replace(times=np.array(times))))
    with pytest.raises(ValueError, match="each frame"):
        prepare(replace(case, forcing=forcing._replace(rain=forcing.rain[:-1])))
    with pytest.raises(ValueError, match="Green-Ampt"):
        prepare(replace(case, params=case.params._replace(ka=np.ones_like(case.params.ksv))))
    with pytest.raises(ValueError, match="river_n"):
        prepare(replace(case, params=case.params._replace(river_n=case.params.river_n[:-1])))


def test_edited_case_arrays_are_checked_before_integration(case):
    for name in case.initial._fields:
        values = getattr(case.initial, name)
        for bad in (values[:1], np.full_like(values, -0.1), np.full_like(values, np.nan)):
            with pytest.raises(ValueError, match=name):
                prepare(replace(case, initial=case.initial._replace(**{name: bad})))
    for ksv in (case.params.ksv[:, None], case.params.ksv.astype(complex)):
        with pytest.raises(ValueError, match="ksv"):
            prepare(replace(case, params=case.params._replace(ksv=ksv)))

    inactive = case.params._replace(ksv=np.zeros_like(case.params.ksv, dtype=int))
    initial = case.initial._replace(river=np.zeros_like(case.initial.river, dtype=int))
    model = prepare(replace(case, params=inactive, initial=initial))
    assert model.default_inputs.ksv.dtype == model.initial_river_depth.dtype == np.float64
    model.run(model.start(), model.default_inputs, steps=1).check()


def test_explicit_gauge_validation(case):
    with pytest.raises(ValueError, match="Duplicate gauge"):
        prepare(replace(case, gauge_river=np.array([0, 0])))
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


def test_input_ownership_and_validation(case):
    model = prepare(case, limit=16)
    other = prepare(case, limit=16)
    u = model.default_inputs
    fields = {key: aligned_array(getattr(u, key)) for key in ("slope_n", "rain", "ksv")}
    depth = aligned_array(model.initial_river_depth)
    inputs = u.replace(**fields)
    start = model.start(river_depth=depth)
    for array in (*fields.values(), depth):
        array[:] = -1
    for key in fields:
        np.testing.assert_array_equal(getattr(inputs, key), getattr(u, key))
    np.testing.assert_array_equal(start.river_depth, model.initial_river_depth)
    start.check()
    with pytest.raises(ArithmeticError, match="Nonfinite"):
        start.check(np.nan)
    end = model.run(start, inputs, steps=1).end
    end.check()

    for bad in ([1.0], np.ones((len(u.slope_n), 1)), 1j, True):
        with pytest.raises((TypeError, ValueError), match="slope_n"):
            u.replace(slope_n=bad)
    for bad in (0, -1, 1.5, True, np.int64(30)):
        with pytest.raises(ValueError, match="river_dt"):
            model.with_settings(river_dt=bad)
    with pytest.raises(ValueError, match="enable_reverse"):
        model.with_settings(enable_reverse=1)
    with pytest.raises(ValueError, match="limit"):
        model.with_settings(limit=True)
    for operation in (
        lambda: model.new_period(other.start()),
        lambda: model.adjust_river_depth(other.start(), river_depth=model.initial_river_depth),
        lambda: model.run(start, other.default_inputs, steps=1),
    ):
        with pytest.raises(ValueError):
            operation()

    with pytest.raises(ValueError, match="river_depth"):
        model.adjust_river_depth(end, river_depth=[1.0])
    outlet_depth = np.array(end.river_depth)
    outlet_depth[np.asarray(model.river_outlet)] = 0.1
    model.start(river_depth=outlet_depth).check()
    overflow = end.river_depth.at[1].set(np.finfo(np.float64).max)
    for depth in (-np.ones_like(outlet_depth), outlet_depth, np.full_like(outlet_depth, np.nan), overflow):
        invalid, delta = model.adjust_river_depth(end, river_depth=depth)
        assert not invalid.status.ok and np.isnan(delta)
        np.testing.assert_array_equal(invalid.river_depth, end.river_depth)
        np.testing.assert_array_equal(invalid.storage_reference, end.storage_reference)

    failed = model.run(start, u.replace(slope_n=u.slope_n * 0), steps=1)
    restarted = model.new_period(failed.end)
    assert not restarted.status.ok
    with pytest.raises(ArithmeticError):
        restarted.check()
    with pytest.raises(ArithmeticError):
        model.run(restarted, u, steps=1).check()


def test_conductivity_changes_preserve_the_active_process_mask(case):
    model = prepare(case, limit=16)
    u = model.default_inputs
    assert np.all(u.ksv > 0)
    wet = model.run(model.start(), u.replace(ksv=u.ksv * 2), steps=1)
    wet.check()
    assert np.any(wet.end.infiltrated > model.start().infiltrated)
    for ksv in (u.ksv.at[0].set(0), -u.ksv):
        with pytest.raises(ArithmeticError, match="invalid input"):
            model.run(model.start(), u.replace(ksv=ksv), steps=1).check()

    inactive = prepare(replace(case, params=case.params._replace(ksv=np.zeros_like(u.ksv))), limit=16)
    baseline = inactive.run(inactive.start(), inactive.default_inputs, steps=1)
    baseline.check()
    np.testing.assert_array_equal(baseline.end.infiltrated, inactive.start().infiltrated)
    enabled = inactive.default_inputs.replace(ksv=u.ksv)
    with pytest.raises(ArithmeticError, match="invalid input"):
        inactive.run(inactive.start(), enabled, steps=1).check()
