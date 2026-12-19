"""Checks for the locally generated slope and infiltration fixtures."""

import json
import struct

from rri.verification.local.surface import gate_results, prepare


def test_staged_surface_fixtures(tmp_path):
    from rri.domain import load_case

    source = tmp_path / "original"
    source.mkdir()
    marker = b"! local test placeholder\r\n"
    source_lines = [marker] * 966
    source_lines[779] = b"! routing test placeholder\r\n"
    source_lines[965] = b"! infiltration test placeholder\r\n"
    (source / "RRI.f90").write_bytes(b"".join(source_lines))
    root = tmp_path / "probe"
    root.mkdir()
    prepare(root, source)
    data = json.loads((root / "surface-fixtures.json").read_text())
    assert len(data) == 29

    # The probe uses row-major cell order even for westward D8 and confluences.
    raw = (root / "kinematic-16" / "surface-input.bin").read_bytes()
    assert struct.unpack("<ii4d", raw) == (2, 1, 0.0, 0.125, 0.0, 0.0)
    case = load_case(root / "confluence")
    assert case.graph.river_cell.size == 0
    assert case.params.slope_n.tolist() == [0.35, 0.2, 0.65, 0.85]
    assert not case.forcing.rain.any()
    assert (root / "surface_driver.f90").read_bytes().count(marker) == 964


def test_infiltration_gate_checks_ceiling_branch():
    identical = {"different_bits": 0, "max_abs": 0.0}
    row = {
        "state": "storage-ceiling-below",
        "jax_observer_bitwise_equal": True,
        "net_rate_mps": identical,
        "edge_rate_mps": identical,
        "surface_after_m": identical,
        "cumulative_after_m": identical,
        "initial_ceiling_behavior": {
            "starts_below": [True], "fortran_ends_above": [True], "jax_ends_above": [True],
        },
        "infiltration_applied": {"fortran": [True], "jax": [True]},
    }
    result = {"infiltration-limits": {
        "edges_exact_excluding_kinematic_self_edge": True, "results": [row],
    }}
    assert gate_results(result, "I01") == []
    row["initial_ceiling_behavior"]["jax_ends_above"] = [False]
    assert gate_results(result, "I01") == [
        "infiltration-limits/storage-ceiling-below: below_ceiling_can_exceed_it",
    ]
