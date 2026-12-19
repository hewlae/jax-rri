import struct

import numpy as np
import pytest

from rri.verification.local import grid, grid_geometry, grid_outlets


def test_grid_stream_uses_fortran_order_and_validates_size(tmp_path):
    path = tmp_path / "grid-output.bin"
    shape = (2, 3, 1, 1)
    raw = (
        struct.pack("<5i", *shape, 1)
        + np.zeros(13, dtype="<f8").tobytes()
        + np.tile(np.arange(6, dtype="<i4"), 5).tobytes()
        + np.zeros(8, dtype="<i4").tobytes()
        + np.zeros(11, dtype="<f8").tobytes()
    )
    path.write_bytes(raw)
    values = grid_geometry.fortran_values(path, shape)
    np.testing.assert_array_equal(values["direction"], [[0, 2, 4], [1, 3, 5]])
    with pytest.raises(ValueError, match="dimensions or packed counts"):
        grid_geometry.fortran_values(path, (2, 3, 2, 2))
    for damaged, error in ((raw[:-1], "Truncated"), (raw + b"\0", "trailing")):
        path.write_bytes(damaged)
        with pytest.raises(ValueError, match=error):
            grid_geometry.fortran_values(path, shape)


def test_outlet_rejects_truncated_rk_attempt(tmp_path):
    path = tmp_path / "outer-rk.bin"
    path.write_bytes(struct.pack("<i2d", 1, 0.0, 1.0))
    with pytest.raises(ValueError, match="Truncated"):
        grid_outlets.read_rk(path, 2)


def test_grid_prepare_checks_main_hash_before_instrumentation(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "RRI.f90").write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="SHA-256"):
        grid.prepare(tmp_path, source)
    assert not (tmp_path / "geometry.f90").exists()
