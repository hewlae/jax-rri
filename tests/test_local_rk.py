"""The seeded tests distinguish a rejection from an accepted minimum step."""

import numpy as np
import pytest

from rri.runtime import configure_jax
from rri.verification.local.rk import compare, triplet
from rri.verification.local.rk_observation import observe_control


def test_rk_thresholds_and_endpoint_flow():
    configure_jax()
    for ratio in triplet(1.0):
        for dt in triplet(0.1):
            trace = np.asarray(observe_control(ratio, dt))
            rejected = ratio > 1 and dt > 0.1
            assert trace[0, 2] == rejected
            assert (trace[0, 11] == 7.0) == (dt == 0.1)
            assert trace[1, 0] == (0 if rejected else dt)


def test_rk_reference_rejects_incomplete_records(tmp_path):
    configure_jax()
    (tmp_path / "inputs.bin").write_bytes(b"short")
    with pytest.raises(ValueError, match="record size"):
        compare(tmp_path)
