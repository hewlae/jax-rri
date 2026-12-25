"""The sweep orchestration contract without an ifx image or model run."""

import json
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from rri.casefiles import ATTRIBUTION, write_json
from rri import runtime
from rri.verification.simulation import comparison, execution, sweep


@pytest.fixture
def models(tmp_path, monkeypatch):
    def prepare(data, name):
        if name.endswith("-5"):
            raise ValueError("cannot prepare")
        root = data / "cases" / name / "fixture"
        root.mkdir(parents=True)
        write_json(root / "manifest.json", {"case": name, "case_id": root.name, "inputs": {"test": name}})
        return root

    calls = []

    def ifx(command, *, stdout, stderr, env):
        assert command[0] == str(sweep.PROJECT / "scripts/ifx")
        assert command[1::2] == ["--prepared"] * (len(command) // 2)
        assert env["RRI_DATA_ROOT"] == str(tmp_path)
        calls.append(command[2::2])
        exit_code = 0
        for value in command[2::2]:
            prepared = Path(value)
            meta = json.loads((prepared / "manifest.json").read_text())
            name = meta["case"]
            parent = tmp_path / "fortran" / name / meta["case_id"]
            if name.endswith("-8"):
                # A matching prior successful run must never replace a missing new run.
                stale = parent / "run-stale"
                stale.mkdir(parents=True)
                write_json(stale / "run.json", {"case": meta, "status": "success"})
                exit_code = 1
                continue
            root = parent / "run-fresh"
            root.mkdir(parents=True)
            failed = name.endswith("-6")
            status = "failed" if failed else "success"
            write_json(root / "run.json", {"case": meta, "status": status})
            print(f"Fortran {name}: {root}", file=stdout)
            if failed:
                exit_code = 1
        return CompletedProcess(command, exit_code)

    def jax(data, name):
        if name.endswith("-7"):
            raise ArithmeticError("solver failed")
        case = data / "cases" / name / "fixture"
        root = data / "jax" / name / "fixture" / "run-fresh"
        root.mkdir(parents=True)
        write_json(root / "run.json", {"case": json.loads((case / "manifest.json").read_text()), "status": "success"})
        return root

    def compare(data, jax_run, fortran_run):
        name = jax_run.parents[1].name
        assert fortran_run == data / "fortran" / name / "fixture" / "run-fresh"
        output = jax_run / "comparison.json"
        passed = not name.endswith("-9")
        thresholds = {} if name.endswith("-10") else {
            "runoff": {"passed": passed, "limit": 1.0, "observed": 0.0 if passed else 2.0},
        }
        if name.endswith("-12"):
            thresholds["runoff"]["observed"] = 2.0
        write_json(output, {"thresholds": thresholds})
        return output

    configured = []
    monkeypatch.setattr(sweep, "BATCH_SIZE", 3)
    monkeypatch.setattr(sweep, "prepare", prepare)
    monkeypatch.setattr(sweep.subprocess, "run", ifx)
    monkeypatch.setattr(runtime, "configure_jax", lambda: configured.append(True))
    monkeypatch.setattr(execution, "run_case", jax)
    monkeypatch.setattr(comparison, "compare_saved", compare)
    return calls, configured


def test_sweep_success(tmp_path, models):
    calls, configured = models
    summary = sweep.run_sweep(tmp_path, seed=20261215, start=0, count=4)
    report = json.loads(summary.read_text())
    assert report["passed"]
    assert report["seed"] == 20261215
    assert report["generator_version"] == sweep.GENERATOR_VERSION
    assert report["attribution"] == ATTRIBUTION
    assert report["derived_program"]
    assert report["totals"] == {"success": 4, "failed": 0, "preparation_failed": 0, "uncompared": 0, "compared": 4, "prepared": 4}
    assert [len(batch) for batch in calls] == [3, 1]
    assert len(configured) == 1
    for index, row in enumerate(report["cases"]):
        assert row["index"] == index
        assert row["name"] == f"synthetic-random-v1-20261215-{index}"
        assert row["case_id"] == "fixture"
        assert all(Path(row[key]).exists() for key in ("prepared", "fortran_run", "jax_run", "comparison"))


def test_sweep_continues_after_failures(tmp_path, models):
    calls, configured = models
    with pytest.raises(sweep.SweepError) as failed:
        sweep.run_sweep(tmp_path, seed=42, start=5, count=7)
    report = json.loads(failed.value.summary.read_text())
    assert not report["passed"]
    assert report["totals"] == {"success": 1, "failed": 1, "preparation_failed": 1, "uncompared": 4, "compared": 2, "prepared": 6}
    assert [len(batch) for batch in calls] == [2, 3, 1]
    assert len(configured) == 1
    rows = {row["index"]: row for row in report["cases"]}
    assert "cannot prepare" in rows[5]["preparation_error"]
    assert Path(rows[6]["fortran_run"]).is_dir()
    assert "run status is failed" in rows[6]["fortran_error"]
    assert "solver failed" in rows[7]["jax_error"]
    assert "found 0" in rows[8]["fortran_error"]
    assert "fortran_run" not in rows[8]
    assert rows[9]["failed_thresholds"] == ["runoff"]
    assert Path(rows[10]["comparison"]).is_file()
    assert "no parity thresholds" in rows[10]["comparison_error"]
    assert rows[11]["status"] == "success"


def test_sweep_rejects_out_of_range_indices(tmp_path, models):
    calls, configured = models
    with pytest.raises(sweep.SweepError) as failed:
        sweep.run_sweep(tmp_path, seed=42, start=2**32 - 1, count=2)
    report = json.loads(failed.value.summary.read_text())
    assert not report["passed"]
    assert "uint32" in report["error"]
    assert calls == configured == []


@pytest.mark.parametrize("failed", [False, True])
def test_sweep_cli_prints_summary_and_propagates_failure(tmp_path, monkeypatch, capsys, failed):
    import sys

    from rri.verification import __main__ as cli

    summary = tmp_path / "summary.json"

    def run(data, *, seed, count, start):
        assert (data, seed, count, start) == (tmp_path, 42, 3, 5)
        if failed:
            raise sweep.SweepError(summary)
        return summary

    def require_data(*, ifx):
        assert not ifx
        return tmp_path

    monkeypatch.setattr(sweep, "run_sweep", run)
    monkeypatch.setattr(cli, "require_data", require_data)
    monkeypatch.setattr(sys, "argv", ["rri-verify", "sweep", "--seed", "42", "--count", "3", "--start", "5"])
    if failed:
        with pytest.raises(SystemExit) as error:
            cli.main()
        assert error.value.code == 1
        assert str(summary) in capsys.readouterr().err
    else:
        cli.main()
        assert capsys.readouterr().out.strip() == str(summary)



def test_sweep_rejects_a_passing_flag_when_observed_exceeds_limit(tmp_path, models):
    with pytest.raises(sweep.SweepError) as failed:
        sweep.run_sweep(tmp_path, seed=42, start=12, count=1)
    report = json.loads(failed.value.summary.read_text())
    (row,) = report["cases"]
    assert row["status"] == "uncompared"
    assert "Invalid parity threshold: runoff" in row["comparison_error"]
