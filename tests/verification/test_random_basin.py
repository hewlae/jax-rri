"""Exercise random CUI input generation without original sources or data."""

import numpy as np
import pytest

from rri.casefiles import inventory
from rri.domain import D8, load_case
from rri.verification.cases.random import random_basin, random_name
from rri.verification.cases.synthetic import write_synthetic_basin


@pytest.mark.parametrize("seed,index", [
    (0, 0), (0, 2**32 - 1), (2**32 - 1, 2**32 - 1),
])
def test_random_name_accepts_uint32_bounds(seed, index):
    name = random_name(seed, index)
    assert name == f"synthetic-random-v1-{seed}-{index}"
    assert random_basin(name) is not None


@pytest.mark.parametrize("value", [-1, 2**32, True, 1.0, "1"])
def test_random_name_rejects_non_uint32_coordinates(value):
    with pytest.raises(ValueError, match="seed"):
        random_name(value, 0)
    with pytest.raises(ValueError, match="index"):
        random_name(0, value)


@pytest.mark.parametrize("suffix", ["00-1", "1-01", "+1-1", "１-1", "1-1\n", "1-4294967296"])
def test_random_basin_rejects_noncanonical_names(suffix):
    assert random_basin(f"synthetic-random-v1-{suffix}") is None


@pytest.mark.parametrize(("index", "outlet_col", "accumulation"), [
    (0, 0, [8, 6, 4, 2]),
    (1, 3, [2, 3, 6, 8]),
    (3, 0, [8, 6, 3, 2]),
    (5, 3, [2, 4, 6, 8]),
])
def test_random_cui_topologies_and_initial_storage(tmp_path, index, outlet_col, accumulation):
    basin = random_basin(random_name(0, index))
    assert basin is not None
    write_synthetic_basin(tmp_path, basin)
    case = load_case(tmp_path)

    counts = np.loadtxt(tmp_path / "accumulation.asc", skiprows=6, dtype=int)
    np.testing.assert_array_equal(counts, [[1, 1, 1, 1], accumulation])
    np.testing.assert_array_equal(case.graph.river_cell, [4, 5, 6, 7])
    np.testing.assert_array_equal(np.flatnonzero(case.graph.river_outlet), [outlet_col])
    assert case.gauge_names == ("upstream", "downstream")
    assert len(np.unique(case.gauge_river)) == 2
    assert not np.any(case.graph.river_outlet[case.gauge_river])
    assert case.dt == 300
    assert case.steps == 24
    np.testing.assert_array_equal(case.snapshots, [6, 12, 18, 24])
    for row, values in enumerate(basin.direction):
        for col, direction in enumerate(values):
            if direction:
                dr, dc = D8[direction]
                assert basin.elevation[row][col] > basin.elevation[row + dr][col + dc]

    initial_volume = (
        case.graph.area * np.sum(case.initial.slope + case.initial.infiltration)
        + case.graph.river_area @ case.initial.river
    )
    assert basin.initial_storage_m3 == pytest.approx(initial_volume, abs=1e-10)
    np.testing.assert_allclose(
        np.diff(case.forcing.times) @ case.forcing.rain[1:].sum(axis=1)
        * case.graph.area,
        basin.cumulative_rain_m3(7200),
        atol=1e-10,
        rtol=0,
    )


def test_random_inputs_replay_independently_and_vary_by_coordinate(tmp_path):
    name = random_name(0, 1)
    basin = random_basin(name)
    assert basin is not None
    write_synthetic_basin(tmp_path / "first", basin)

    for directory, seed, index in (("next", 0, 2), ("other", 1, 1)):
        different = random_basin(random_name(seed, index))
        assert different is not None
        assert different.elevation != basin.elevation
        assert different.rain_mmh != basin.rain_mmh
        assert different.slope_initial != basin.slope_initial
        write_synthetic_basin(tmp_path / directory, different)
        assert inventory(tmp_path / "first") != inventory(tmp_path / directory)

    replayed = random_basin(name)
    assert replayed is not None
    write_synthetic_basin(tmp_path / "replayed", replayed)
    assert inventory(tmp_path / "first") == inventory(tmp_path / "replayed")


@pytest.mark.parametrize("command", ["prepare", "jax", "fortran"])
@pytest.mark.parametrize("name", ["unknown", "synthetic-random-v1-00-1", "synthetic-random-v2-0-1"])
def test_cli_rejects_unregistered_names(monkeypatch, capsys, command, name):
    import sys

    from rri.verification import __main__ as cli

    monkeypatch.setattr(sys, "argv", ["rri-verify", command, name])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert name in capsys.readouterr().err


def test_random_case_cli_prepare_jax_resume_fortran_and_compare(tmp_path, monkeypatch):
    import json
    import sys
    from subprocess import CompletedProcess

    from rri.casefiles import sha256_file, write_json
    from rri.execution import run_input
    from rri.verification import __main__ as cli
    from rri.verification.reference import build as reference_build, execution as reference_execution

    def invoke(command, *args):
        monkeypatch.setattr(sys, "argv", ["rri-verify", command, *map(str, args)])
        cli.main()

    monkeypatch.setattr(cli, "require_data", lambda **_: tmp_path)
    name = random_name(0, 1)
    case_id = "bec0d2193d1cc607"
    invoke("prepare", name)
    prepared = tmp_path / "cases" / name / case_id
    assert prepared.is_dir()
    first = (prepared / "manifest.json").read_bytes()
    invoke("prepare", random_name(0, 2))
    invoke("prepare", name)
    assert (prepared / "manifest.json").read_bytes() == first

    invoke("jax", name)
    (original,) = (tmp_path / "jax" / name / case_id).glob("run-*")
    invoke("jax", name, "--resume", original / "checkpoint-000006.npz")
    (resumed,) = set(original.parent.glob("run-*")) - {original}
    with np.load(original / "series.npz") as original_series, np.load(resumed / "series.npz") as resumed_series:
        for field in original_series:
            np.testing.assert_array_equal(original_series[field], resumed_series[field])

    build = tmp_path / "build"
    build.mkdir()
    binary = build / reference_build.BINARY
    binary.write_text("ifx output double")
    write_json(build / "build.json", {"binary_sha256": sha256_file(binary)})

    def run_reference(command, *, cwd, **kwargs):
        assert command == [str(binary)]
        run_input(cwd / "RRI_Input.txt")
        return CompletedProcess(command, 0)

    monkeypatch.setattr(reference_execution, "build", lambda _: build)
    monkeypatch.setattr(reference_execution.subprocess, "run", run_reference)
    invoke("fortran", name)
    (fortran,) = (tmp_path / "fortran" / name / case_id).glob("run-*")

    invoke("compare", resumed, fortran, "--check")
    (report,) = (tmp_path / "verification").glob("compare-*/comparison.json")
    result = json.loads(report.read_text())
    assert result["case"]["case_id"] == case_id
    assert result["jax_provenance"]
    assert result["snapshots"]["qr_river"]["count"] == 12
    assert result["thresholds"]
    assert all(threshold["passed"] for threshold in result["thresholds"].values())

    snapshot = fortran / "work/out/hs_000004.out"
    depths = np.loadtxt(snapshot)
    depths[0, 0] += 0.00002
    np.savetxt(snapshot, depths, fmt="%.5f")
    with pytest.raises(ArithmeticError, match="slope_depth_m_max_abs"):
        invoke("compare", resumed, fortran, "--check")

    manifest = resumed / "run.json"
    changed = json.loads(manifest.read_text())
    changed["case"]["case"] = "synthetic-random-v1-00-1"
    write_json(manifest, changed)
    with pytest.raises(ValueError, match="noncanonical"):
        invoke("compare", resumed, fortran, "--check")


def test_custom_prepared_case_can_resume_and_compare(tmp_path):
    import json
    import shutil

    from rri.casefiles import write_json
    from rri.execution import run_input
    from rri.runtime import configure_jax
    from rri.verification.simulation.comparison import compare_saved
    from rri.verification.simulation.execution import run_case
    from rri.verification.cases.official import prepare

    configure_jax()
    fixed_name = "synthetic-coupled"
    fixed = prepare(tmp_path, fixed_name)
    original = run_case(tmp_path, fixed_name)
    custom_name = "synthetic-user-case"
    custom = prepare(tmp_path, custom_name, source=fixed / "input", changes={})
    metadata = json.loads((custom / "manifest.json").read_text())
    custom_run = shutil.copytree(original, tmp_path / "jax" / custom_name / custom.name / original.name)
    run_record = json.loads((custom_run / "run.json").read_text())
    write_json(custom_run / "run.json", run_record | {"case": metadata})

    from argparse import Namespace

    resumed = run_case(tmp_path, custom_name, Namespace(
        resume=custom_run / "checkpoint-000006.npz", fortran=None, epsilon=None,
        max_attempts=None, absolute_error=None, step_scale=None, river_average=None,
        river_flux_tolerance=None,
    ))
    reference = tmp_path / "reference-double"
    work = shutil.copytree(custom / "input", reference / "work")
    run_input(work / "RRI_Input.txt")
    write_json(reference / "run.json", {"status": "success", "case": metadata, "build": {}})
    report = compare_saved(tmp_path, resumed, reference)
    result = json.loads(report.read_text())
    assert result["thresholds"] == {}
    assert result["snapshots"]["qr_river"]["count"] == 12
    with pytest.raises(ValueError, match="No parity thresholds defined"):
        compare_saved(tmp_path, resumed, reference, check=True)
