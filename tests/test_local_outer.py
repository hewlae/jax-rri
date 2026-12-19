"""Structural checks on the locally generated Fortran probes."""

import struct

import pytest

from rri.verification.local.outer import instrument
from rri.verification.local.outer_comparison import read_rk


def test_instrument_uses_pinned_line_positions(tmp_path):
    source = tmp_path / "RRI.f90"
    source.write_bytes(b"".join(f"! {line}\r\n".encode() for line in range(1, 1001)))
    recorded = instrument(source, record=True).splitlines()
    quiet = instrument(source, record=False).splitlines()
    assert [line for line in recorded if line.startswith(b"!")] == [line for line in quiet if line.startswith(b"!")]
    assert recorded[recorded.index(b"! 650") - 1] == b"  write(outer_rk) qr_idx, vr_temp"
    assert sum(b"write(outer_rk) qr_idx, vr_temp" in line for line in recorded) == 6
    assert all(b"outer_rk" not in line for line in quiet)
    assert any(b"write(outer_end)" in line for line in quiet)


def test_rk_stream_rejects_incomplete_attempt(tmp_path):
    stream = tmp_path / "outer-rk.bin"
    stream.write_bytes(struct.pack("<idd", 1, 0.0, 1.0))
    with pytest.raises(ValueError, match="Truncated stream"):
        read_rk(stream, 1)
