import math

import pytest

from rri.runtime import configure_jax
from rri.verification.local import river


@pytest.fixture
def river_output(tmp_path):
    configure_jax()
    cases = river._cases()
    records = []
    for flow, rate, gradient, depth, donor, _ in river._jax_rows(cases):
        records.append(river._OUTPUT_RECORD.pack(*flow, *rate, *gradient, 0, *depth, 0, *donor, 0))
    (tmp_path / "boundary-input.bin").write_bytes(river._input_bytes())
    (tmp_path / "boundary-quiet.bin").write_bytes(b"".join(records))
    (tmp_path / "boundary-output.bin").write_bytes(b"".join(records))
    return tmp_path


def test_river_comparison_checks_all_states(river_output):
    report = river.compare(river_output)
    assert len(report["cases"]) == 19
    assert report["fortran_observer_bitwise_equal"]
    assert report["failures"] == []
    assert report["cases"]["donor-below"]["donor_jax"][0] == -1
    assert report["cases"]["donor-equal"]["donor_jax"][0] == 1
    assert not report["cases"]["forward-wet-equal"]["wet_jax"][0]
    assert report["cases"]["forward-wet-above"]["wet_jax"][0]


def test_river_comparison_reports_mismatches(river_output):
    output = river_output / "boundary-output.bin"
    raw = output.read_bytes()
    row = list(river._OUTPUT_RECORD.unpack_from(raw))
    row[0] += 1.0
    row[3] -= 1.0
    row[12] *= -1
    output.write_bytes(river._OUTPUT_RECORD.pack(*row) + raw[river._OUTPUT_RECORD.size:])
    report = river.compare(river_output)
    assert not report["fortran_observer_bitwise_equal"]
    assert set(report["failures"]) == {
        "donor-below: donor",
        "donor-below: flow",
        "donor-below: net_rate",
        "donor-below: fortran_observer_bitwise_equal",
    }


@pytest.mark.parametrize("damage", ["truncated", "trailing", "nonfinite", "input"])
def test_river_comparison_rejects_corruption(river_output, damage):
    output = river_output / "boundary-output.bin"
    raw = output.read_bytes()
    if damage == "truncated":
        output.write_bytes(raw[:-1])
    elif damage == "trailing":
        output.write_bytes(raw + b"\x00")
    elif damage == "nonfinite":
        row = list(river._OUTPUT_RECORD.unpack_from(raw))
        row[0] = math.nan
        output.write_bytes(river._OUTPUT_RECORD.pack(*row) + raw[river._OUTPUT_RECORD.size:])
    else:
        (river_output / "boundary-input.bin").write_bytes(b"")
    with pytest.raises(ValueError, match="river"):
        river.compare(river_output)


def test_river_prepare_rejects_wrong_original(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    root = tmp_path / "run"
    root.mkdir()
    (source / "RRI_Riv.f90").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="SHA-256"):
        river.prepare(root, source)
    assert list(root.iterdir()) == []
