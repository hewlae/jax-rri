import struct

import numpy as np
import pytest

from rri.verification.local import basin, basin_comparison, basin_reference


def test_basin_head_drop_uses_stage_and_downstream_bed():
    native = {
        "bed": np.array([10., 11.]), "river_coords": np.array([[3, 2], [3, 1]]),
        "downstream": np.array([-1, 0]), "river_domain": np.array([1, 1]), "diffusion": np.array([1, 1]),
    }
    point = {"index_1based": [2, 2]}
    depths = np.array([[0., 0.], [2., 0.5]]), np.array([[0., 0.], [2., 1.25]])
    assert basin_comparison._head_drop(point, depths, native) == {
        "downstream_cell_1based": [3, 2], "jax_m": -0.5, "fortran_m": 0.25,
    }
    for key, values in (("river_domain", [2, 1]), ("diffusion", [1, 0]), ("downstream", [-1, -1])):
        assert basin_comparison._head_drop(point, depths, {**native, key: values}) is None


def test_basin_shared_state_stream_layout(tmp_path):
    stream = tmp_path / "river-start.bin"
    basin._write_start(
        stream, (3, 4), np.array([[1, 1], [3, 4]]), np.array([[3, 4]]),
        np.array([12.25]), np.array([0.5, 1.25]), np.zeros(2), 0, 60.0,
    )
    expected = (
        struct.pack("<6id", 4, 3, 1, 2, 2137, 0, 60.0)
        + struct.pack("<2id", 3, 4, 12.25)
        + struct.pack("<2i2d", 1, 1, 0.5, 0.0)
        + struct.pack("<2i2d", 3, 4, 1.25, 0.0)
    )
    assert stream.read_bytes() == expected


def test_basin_rejects_invalid_shared_state(tmp_path):
    with pytest.raises(ValueError, match="shared basin state"):
        basin._write_start(
            tmp_path / "river-start.bin", (1, 1), np.array([[1, 1]]), np.array([[1, 1]]),
            np.array([np.nan]), np.zeros(1), np.zeros(1), 0, 60.0,
        )


def test_basin_rejects_wrong_native_source(tmp_path):
    source = tmp_path / "RRI.f90"
    source.write_bytes(b"unknown")
    target = tmp_path / "instrumented.f90"
    with pytest.raises(ValueError, match="SHA-256"):
        basin_reference.instrument_main(source, target)
    assert not target.exists()


def test_basin_runs_both_observer_modes_with_same_executable(tmp_path, monkeypatch):
    compiled = tmp_path / "compiled"
    compiled.mkdir()
    for name in basin.TRIALS:
        (tmp_path / name).mkdir()
    calls = []

    def run(args, *, cwd, **kwargs):
        calls.append((args, cwd))
        if args[-1] == "record":
            (cwd / "river-attempts.bin").touch()

    monkeypatch.setattr(basin.subprocess, "run", run)
    basin.run_ifx(tmp_path, compiled)

    assert len(calls) == 6
    assert all(args[0] == "ifx" for args, _ in calls[:2])
    assert calls[2:] == [
        ([tmp_path / "basin-probe", "record"], tmp_path / "fixed-1"),
        ([tmp_path / "basin-probe", "record"], tmp_path / "fixed-60"),
        ([tmp_path / "basin-probe", "record"], tmp_path / "adaptive"),
        ([tmp_path / "basin-probe", "quiet"], tmp_path / "adaptive-end-only"),
    ]


def test_basin_rejects_corrupt_binary_stream(tmp_path):
    path = tmp_path / "river-attempts.bin"
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="Empty"):
        basin_comparison.read_attempts(path, 2)
    path.write_bytes(struct.pack("<2d", 0.0, 60.0))
    with pytest.raises(ValueError, match="Truncated"):
        basin_comparison.read_attempts(path, 2)
