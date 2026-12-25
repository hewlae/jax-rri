"""Checks on the hydraulic comparison itself, independent of the reference solver."""

import numpy as np
import pytest

from rri.verification.local.hydraulic import Gates


def test_elementwise_limits_and_diagnostics(tmp_path):
    gates = Gates(tmp_path)
    # Reference area scales only the absolute part. Use the larger of the two bounds.
    gates.compare("storage", [1e-9, 1e-9, 1e6 + .009], [0, 0, 1e6], "volume", area=[1, .5, .5],
                  coords=np.array([[1, 2], [1, 3], [1, 4]]))
    gates.compare("rain", [0.], [-0.], "rain_rate")
    gates.equal("index", [1, 2], [1, 2])
    report = gates.finish()
    assert report["failures"] == ["storage", "rain"]
    check = report["checks"]["storage"]
    assert check["all_failed_indices_1based"] == [[2]]
    assert check["first_failure"]["cell_1based"] == [1, 3]
    assert check["first_failure"]["ratio"] == 2
    assert check["max_normalized"] == check["first_failure"]
    assert check["max_absolute"]["index_1based"] == [3]
    with np.load(tmp_path / "comparison-arrays.npz") as arrays:
        assert np.signbit(arrays["rain_fortran"][0])


@pytest.mark.parametrize(("actual", "expected"), [([], []), ([0], [0, 1]), ([np.nan], [1]), (1, np.inf)])
def test_invalid_arrays_cannot_pass(tmp_path, actual, expected):
    gates = Gates(tmp_path)
    gates.compare("depth", actual, expected, "depth")
    assert gates.finish()["failures"] == ["depth"]


def test_requires_valid_area_and_at_least_one_comparison(tmp_path):
    gates = Gates(tmp_path)
    for area in (None, 0, -1, np.nan):
        with pytest.raises(ValueError):
            gates.compare("volume", 1., 1., "volume", area=area)
    with pytest.raises(ValueError, match="Expected hydraulic checks"):
        gates.finish()


def test_hydraulic_mismatches_are_local_and_reported(tmp_path):
    checks = Gates(tmp_path)
    checks.compare("flow", [-1.0, 3.0], [1.0, 3.0], "flow")
    checks.compare("nan", [np.nan], [1.0], "depth")
    checks.equal("empty", [], [])
    checks.compare("time", [1.0], [1.0 + 1e-12], "time")
    result = checks.finish()
    assert result["failures"] == ["flow", "nan", "empty"]
    assert result["checks"]["flow"]["first_failure"]["index_1based"] == [1]
