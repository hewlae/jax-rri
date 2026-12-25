"""Exercise synthetic verification without original sources or official input files."""

import json
import shutil
import subprocess
import sys

import numpy as np
import pytest

from rri.casefiles import inventory, sha256_file, write_json
from rri.execution import run_input
from rri.verification import __main__ as cli
from rri.verification.reference import build as reference_build, execution as reference_execution
from rri.verification.simulation.comparison import compare_saved
from rri.verification.cases.official import CASES, VARIANTS, prepare
from rri.verification.cases.synthetic import SYNTHETIC_CASE


CASE_ID = "c21ec8c7a4dcaec7"


def _cli(monkeypatch, data, *args):
    monkeypatch.setenv("RRI_DATA_ROOT", str(data))
    monkeypatch.setattr(sys, "argv", ["rri-verify", *map(str, args)])
    cli.main()


def test_prepare_regenerates_identical_inputs_and_rejects_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("RRI_UPSTREAM_ROOT", str(tmp_path / "missing-upstream"))
    first = prepare(tmp_path, SYNTHETIC_CASE)
    assert first.name == CASE_ID
    manifest = json.loads((first / "manifest.json").read_text())
    assert manifest["case"] == SYNTHETIC_CASE
    assert manifest["inputs"] == inventory(first / "input")
    assert len(manifest["inputs"]) == 9
    assert prepare(tmp_path, SYNTHETIC_CASE) == first
    shutil.rmtree(first)
    assert prepare(tmp_path, SYNTHETIC_CASE) == first
    assert json.loads((first / "manifest.json").read_text()) == manifest

    (first / "input/rain.txt").write_text("modified\n")
    # Updating the saved manifest to match the edits cannot bypass regeneration.
    write_json(first / "manifest.json", manifest | {"inputs": inventory(first / "input")})
    with pytest.raises(ValueError, match="differs from regeneration"):
        prepare(tmp_path, SYNTHETIC_CASE)


@pytest.mark.parametrize("command", ["prepare", "fortran"])
@pytest.mark.parametrize("selection, expected", [
    ((), CASES), (("--variants",), tuple(VARIANTS)), ((SYNTHETIC_CASE,), (SYNTHETIC_CASE,)),
])
def test_cli_selection_preserves_defaults_and_accepts_explicit_synthetic(
    command, selection, expected, tmp_path, monkeypatch,
):
    names = []

    def prepared(data, name):
        names.append(name)
        return data / "cases" / name

    monkeypatch.setattr(cli, "require_data", lambda **_: tmp_path)
    monkeypatch.setattr(cli, "prepare", prepared)
    monkeypatch.setattr(reference_execution, "build", lambda data: data / "mock-build")
    monkeypatch.setattr(reference_execution, "run", lambda data, root, build: root)
    _cli(monkeypatch, tmp_path, command, *selection)
    assert tuple(names) == expected


@pytest.fixture(scope="module")
def completed_runs(tmp_path_factory):
    data = tmp_path_factory.mktemp("synthetic-verification")
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("RRI_UPSTREAM_ROOT", str(data / "missing-upstream"))
        _cli(monkeypatch, data, "prepare", SYNTHETIC_CASE)
        _cli(monkeypatch, data, "jax", SYNTHETIC_CASE)

    prepared = data / "cases" / SYNTHETIC_CASE / CASE_ID
    jax_run, = (data / "jax" / SYNTHETIC_CASE / CASE_ID).glob("run-*")
    fortran = data / "reference-double"
    work = fortran / "work"
    shutil.copytree(prepared / "input", work)
    # Exercise the Fortran artifact reader with RRI-format JAX text. The
    # independent numerical comparison uses an actual original-model run.
    run_input(work / "RRI_Input.txt")
    case = json.loads((prepared / "manifest.json").read_text())
    assert all(inventory(work)[name] == digest for name, digest in case["inputs"].items())
    write_json(fortran / "run.json", {
        "case": case, "status": "success", "build": {"compiler": "pytest reference double"},
        "settings": {
            "slope_dt_seconds": 300, "initial_river_dt_seconds": 30,
            "steps": 24, "snapshot_steps": [6, 12, 18, 24],
        },
        "outputs": {name: digest for name, digest in inventory(work).items() if name not in case["inputs"]},
    })
    return data, jax_run, fortran


@pytest.mark.parametrize("rewrites_input", [False, True])
def test_reference_run_checks_copied_inputs_after_execution(
    completed_runs, tmp_path, monkeypatch, rewrites_input,
):
    _, _, template = completed_runs
    prepared = prepare(tmp_path, SYNTHETIC_CASE)
    build = tmp_path / "build"
    build.mkdir()
    binary = build / reference_build.BINARY
    binary.write_text("reference runner test double")
    write_json(build / "build.json", {"binary_sha256": sha256_file(binary)})

    def run_reference(command, *, cwd, **kwargs):
        assert command == [str(binary)]
        record = json.loads((template / "run.json").read_text())
        for name in record["outputs"]:
            shutil.copyfile(template / "work" / name, cwd / name)
        if rewrites_input:
            (cwd / "rain.txt").write_text("changed by reference")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(reference_execution.subprocess, "run", run_reference)
    if rewrites_input:
        with pytest.raises(ValueError, match="does not match case provenance"):
            reference_execution.run(tmp_path, prepared, build)
    else:
        reference_execution.run(tmp_path, prepared, build)
    manifest, = (tmp_path / "fortran").glob("*/*/run-*/run.json")
    assert json.loads(manifest.read_text())["status"] == ("failed" if rewrites_input else "success")
    assert prepare(tmp_path, SYNTHETIC_CASE) == prepared


def _report_paths(data):
    return set((data / "verification").glob("*/comparison.json"))


def _new_report(data, previous):
    path, = _report_paths(data) - previous
    return json.loads(path.read_text())


def test_compare_check_records_scope_and_passes(completed_runs, monkeypatch):
    data, jax_run, fortran = completed_runs
    previous = _report_paths(data)
    _cli(monkeypatch, data, "compare", jax_run, fortran, "--check")
    result = _new_report(data, previous)
    assert result["case"]["case_id"] == CASE_ID
    assert result["build"]["compiler"] == "pytest reference double"
    assert result["fortran_run_manifest"] == str(fortran / "run.json")
    assert "fortran_output_sha256" not in result
    assert result["jax_provenance"]["project_source_sha256"]
    assert result["comparison_scope"]["snapshot_times_s"] == [1800, 3600, 5400, 7200]
    assert result["comparison_scope"]["gauge_times_s"] == [3600, 7200]
    assert len(result["comparison_scope"]["storage_times_s"]) == 24
    assert result["hydro"]["count"] == result["hydro_stage"]["count"] == 4
    assert result["snapshots"]["hs"]["count"] == 32
    assert result["snapshots"]["hr_river"]["count"] == result["snapshots"]["qr_river"]["count"] == 12
    assert all(check["passed"] for check in result["thresholds"].values())


@pytest.fixture
def copied_runs(completed_runs, tmp_path):
    data, jax_run, reference_run = completed_runs
    shutil.copytree(data / "cases", tmp_path / "cases")
    return (tmp_path, shutil.copytree(jax_run, tmp_path / "jax-run"),
            shutil.copytree(reference_run, tmp_path / "fortran-run"))


@pytest.mark.parametrize("field, cell, threshold", [
    ("hs", (0, 0), "slope_depth_m_max_abs"),
    ("qr", (1, 1), "interior_river_discharge_m3_s_max_abs"),
])
def test_compare_checks_each_snapshot_and_excludes_river_outlet(copied_runs, field, cell, threshold):
    data, jax_run, fortran = copied_runs
    outlet = fortran / "work/out/qr_000002.out"
    values = np.loadtxt(outlet)
    values[1, -1] += 1.0
    np.savetxt(outlet, values, fmt="%.5f")
    compare_saved(data, jax_run, fortran, check=True)

    # Alter a late, non-maximum value that a maximum-over-time comparison could miss.
    path = fortran / "work/out" / f"{field}_000004.out"
    values = np.loadtxt(path)
    values[cell] += 0.00002
    np.savetxt(path, values, fmt="%.5f")
    previous = _report_paths(data)
    with pytest.raises(ArithmeticError, match=threshold):
        compare_saved(data, jax_run, fortran, check=True)
    check = _new_report(data, previous)["thresholds"][threshold]
    assert check["observed"] > check["limit"] == 5e-6
    assert not check["passed"]


def _rewrite_npz(path, **replacements):
    with np.load(path, allow_pickle=False) as contents:
        arrays = dict(contents)
    np.savez(path, **(arrays | replacements))


def test_matching_bad_balances_fail_independently(copied_runs):
    data, jax_run, fortran = copied_runs
    series = jax_run / "series.npz"
    with np.load(series, allow_pickle=False) as contents:
        storage = contents["storage"]
    storage[0, 3] = 1e-8
    _rewrite_npz(series, storage=storage)
    path = fortran / "work/out/storage.dat"
    rows = np.loadtxt(path, dtype=str)
    rows[1, 5] = "0.1000000E-07"
    np.savetxt(path, rows, fmt="%s")
    previous = _report_paths(data)
    with pytest.raises(ArithmeticError, match="jax_balance_max_abs_m3, fortran_balance_max_abs_m3"):
        compare_saved(data, jax_run, fortran, check=True)
    thresholds = _new_report(data, previous)["thresholds"]
    for model in ("jax", "fortran"):
        assert thresholds[f"{model}_balance_max_abs_m3"] == {
            "limit": 1e-9, "observed": 1e-8, "passed": False,
        }


@pytest.mark.parametrize("fault, message", [
    ("input", "matching input hashes"),
    ("changed_input", "does not match case provenance"),
    ("incomplete", "JAX simulation is incomplete"),
    ("empty", "JAX discharge series"),
    ("nonfinite", "Fortran qr snapshot"),
    ("snapshot_time", "Snapshot timestamp"),
    ("hydro_time", "hydrograph timestamps disagree"),
])
def test_compare_rejects_invalid_artifacts(copied_runs, fault, message):
    data, jax_run, fortran = copied_runs
    if fault == "input":
        manifest = fortran / "run.json"
        record = json.loads(manifest.read_text())
        record["case"]["inputs"]["rain.txt"] = "incorrect"
        write_json(manifest, record)
    elif fault == "changed_input":
        (fortran / "work/rain.txt").write_text("modified\n")
    elif fault == "incomplete":
        path = jax_run / "run.json"
        write_json(path, json.loads(path.read_text()) | {"status": "failed"})
    elif fault == "empty":
        _rewrite_npz(jax_run / "series.npz", discharge=np.empty((2, 0)))
    elif fault == "nonfinite":
        path = fortran / "work/out/qr_000001.out"
        values = np.loadtxt(path)
        values[1, -1] = np.nan  # Reject nonfinite values even outside the river comparison mask.
        np.savetxt(path, values)
    elif fault == "snapshot_time":
        _rewrite_npz(jax_run / "snapshot-000001.npz", step=6.5)
    else:
        path = fortran / "work/hydro.txt"
        values = np.loadtxt(path)
        values[0, 0] = 3599
        np.savetxt(path, values, fmt="%.5f")
    with pytest.raises(ValueError, match=message):
        compare_saved(data, jax_run, fortran, check=True)
