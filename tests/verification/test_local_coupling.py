from struct import Struct

import numpy as np
import pytest

from rri.verification.local import coupling
from rri.verification.local.coupling_exchange import exchange_cases, read_exchange_output, zero_head_cases
from rri.verification.local.coupling_rain import check_rain, check_rain_observers
from rri.verification.local.coupling_support import instrument


def test_instrumentation_preserves_original_bytes(tmp_path):
    source = tmp_path / "original"
    target = tmp_path / "observed"
    source.write_bytes(b"first\r\n\xff second\r\nthird")
    instrument(source, target, {2: "measure\n"})
    assert target.read_bytes() == b"first\r\nmeasure\n\xff second\r\nthird"
    with pytest.raises(ValueError, match="Invalid instrumentation line"):
        instrument(source, target, {4: "measure\n"})


def test_rejects_wrong_source_before_preparing(tmp_path):
    (tmp_path / "RRI.f90").write_text("wrong")
    with pytest.raises(ValueError, match="Unexpected original RRI source"):
        coupling.prepare(tmp_path, tmp_path)


def test_exchange_cases_preserve_exact_boundaries():
    cases = exchange_cases()
    assert len(cases) == 23
    assert cases["bank_below"][-1] < 1 == cases["bank_equal"][-1] < cases["bank_above"][-1]
    _, _, _, _, bank, crest, slope, river = cases["river_two_thirds_equal"]
    assert (slope - crest) * 3 == (river - bank - crest) * 2
    assert len(zero_head_cases()) == 5


@pytest.mark.parametrize("suffix", [b"", b"\0"])
def test_exchange_binary_requires_exact_records(tmp_path, suffix):
    path = tmp_path / "exchange-output.bin"
    path.write_bytes(Struct("<4i3d").pack(3, 2, 0, 1, -0.1, 1.2, 0.3) + suffix)
    dtype = np.dtype([("flags", "<i4", 4), ("state", "<f8", 3)])
    if suffix:
        with pytest.raises(ValueError, match="Unexpected trailing"):
            read_exchange_output(path, 1, dtype)
    else:
        assert read_exchange_output(path, 1, dtype)[0]["flags"].tolist() == [3, 2, 0, 1]
        with pytest.raises(ValueError, match="Truncated stream"):
            read_exchange_output(path, 2, dtype)


def test_rain_gate_checks_acceptance_outlet_reset_and_both_observers():
    step = {
        "step": 1,
        "fortran_retry_crosses_frame_boundary": True,
        "first_different_frame_by_attempt": None,
        "first_different_acceptance_by_attempt": 2,
        "jax_completed_step": True,
        "jax_observer_bitwise_equal": False,
        "both_reset_outlets_to_zero": False,
        "cumulative_out_m3": {"jax": 1.0},
    }
    rain = {"retry": {"steps": [step], "fortran_observer_bitwise_equal": False}}
    derivative = {"out_m3": 1.0, "d_out_d_log_slope_roughness": 0.0}
    assert check_rain(rain, rain, derivative) == [
        f"{mode} retry, external step 1: {reason}"
        for mode in ("forward", "adjoint")
        for reason in ("acceptance differs at trial 2", "the observed JAX result is incomplete or differs from normal execution")
    ]
    assert check_rain_observers(rain, rain) == [
        message
        for mode in ("forward", "adjoint")
        for message in (
            f"{mode} retry: the Fortran observer changed the outlet results",
            f"{mode} retry, step 1: outlet reset differs",
        )
    ]
