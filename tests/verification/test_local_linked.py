import numpy as np
import pytest

from rri.verification.local.hydraulic import Gates
from rri.verification.local.linked_comparison import compare_quiet_slope, quiet_slope_window


def quiet_input(tmp_path):
    lines = [""] * 100
    for index, value in {1: "RRI_Input_Format_Ver1_4_2", 3: "rain.dat", 10: "1", 11: "20",
                         32: "0", 57: "0 0", 61: "0 0"}.items():
        lines[index - 1] = value
    (tmp_path / "RRI_Input.txt").write_text("\n".join(lines) + "\n")
    (tmp_path / "rain.dat").write_text("0 1 1\n0\n15 1 1\n10\n50 1 1\n5\n")
    (tmp_path / "intel.log").write_text("1 / 180\n2 / 180\nshrink (slo): 12.0 5.0625 1\n")
    return tmp_path


def test_quiet_controls_preserve_observed_and_derived_fields(tmp_path):
    quiet = quiet_input(tmp_path)
    gates = Gates(tmp_path)
    coords = np.array([[2, 3]])
    controls, ratio, location = quiet_slope_window(quiet, np.array([40.0]), coords, gates)
    assert not gates.finish()["failures"]
    assert controls["reject"] == [True, False, False]
    assert controls["dt"] == [20, 12, 8]
    assert controls["frame"] == [2, 2, 2]
    assert ratio == 5.0625 and location == 1
    measured = gates.observations["second_window_quiet"]
    assert measured["displayed_post_reject_dt_seconds"] == "12.0"
    assert "unobserved" in measured["accepted_fortran_ratios"]


def test_quiet_comparison_gates_report_a_trial_mismatch(tmp_path):
    gates = Gates(tmp_path)
    expected, ratio, location = quiet_slope_window(quiet_input(tmp_path), np.array([40.0]), np.array([[2, 3]]), gates)
    rows = [dict(zip(("time", "dt", "next_dt", "next_time", "reject"), values, strict=True))
            for values in zip(*(expected[key] for key in ("time", "dt", "next_dt", "next_time", "reject")), strict=True)]
    for row in rows:
        row["time"] += 20
        row["next_time"] += 20
    rows[0].update(ratio=ratio + 1, maxloc=location)
    compare_quiet_slope(gates, "test", rows, [2, 2, 2], 20, (expected, ratio, location))
    assert gates.finish()["failures"] == ["test_displayed_rejected_ratio"]


def test_quiet_controls_refuse_multiple_unresolved_retries(tmp_path):
    quiet = quiet_input(tmp_path)
    with (quiet / "intel.log").open("a") as stream:
        stream.write("shrink (slo): 11.0 7.0 1\n")
    with pytest.raises(ValueError, match="exactly one slope shrink"):
        quiet_slope_window(quiet, np.array([40.0]), np.array([[2, 3]]), Gates(tmp_path))
