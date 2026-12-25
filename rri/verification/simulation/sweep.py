"""Execute and assess a contiguous range of generated verification cases."""

import json
from math import isfinite
import os
from pathlib import Path
import subprocess

from ...casefiles import ATTRIBUTION, write_json
from ...paths import verification_dir
from ..cases.official import prepare
from ..cases.random import GENERATOR_VERSION, random_name
from ..reference.execution import utc_now


PROJECT = Path(__file__).resolve().parents[3]
BATCH_SIZE = 32
MAX_CASES = 10_000


class SweepError(ArithmeticError):
    def __init__(self, summary):
        self.summary = summary
        super().__init__(f"Sweep did not pass for every requested case. See {summary}")


def _read_json(path):
    return json.loads(path.read_text())


def _failure(error):
    return f"{type(error).__name__}: {error}"


def _prepare(data, row):
    name = row["name"]
    prepared = prepare(data, name)
    row["prepared"] = str(prepared)
    meta = _read_json(prepared / "manifest.json")
    case_id = meta["case_id"]
    if meta["case"] != name or prepared != data / "cases" / name / case_id or not meta["inputs"]:
        raise ValueError(f"Invalid prepared case provenance: {prepared}")
    row["case_id"] = case_id


def _fortran(data, rows, output):
    stdout, stderr = output / "fortran.stdout.log", output / "fortran.stderr.log"
    batch = {"stdout": str(stdout), "stderr": str(stderr), "indices": [row["index"] for row in rows]}
    command = [str(PROJECT / "scripts/ifx")]
    for row in rows:
        command.extend(("--prepared", row["prepared"]))
    try:
        with stdout.open("w") as out, stderr.open("w") as err:
            result = subprocess.run(command, stdout=out, stderr=err, env=os.environ | {"RRI_DATA_ROOT": str(data)})
        batch["exit_code"] = result.returncode
        if result.returncode:
            batch["error"] = f"ifx exited with status {result.returncode}"
    except OSError as error:
        batch["error"] = _failure(error)

    # Only use paths announced by this invocation. Failed runs announce their
    # directories too, so a batch failure does not hide other completed runs.
    paths = {row["name"]: [] for row in rows}
    if stdout.is_file():
        for line in stdout.read_text(errors="replace").splitlines():
            marker, delimiter, path = line.partition(": ")
            if delimiter and marker.startswith("Fortran "):
                name = marker.removeprefix("Fortran ")
                if name in paths:
                    paths[name].append(Path(path))
    for row in rows:
        try:
            matches = paths[row["name"]]
            if len(matches) != 1:
                raise ValueError(f"Expected one ifx run announcement, found {len(matches)}")
            (path,) = matches
            parent = data / "fortran" / row["name"] / row["case_id"]
            if path.parent != parent or not path.name.startswith("run-") or path.resolve(strict=True) != path:
                raise ValueError(f"Unexpected Fortran run path: {path}")
            row["fortran_run"] = str(path)
            meta = _read_json(Path(row["prepared"]) / "manifest.json")
            _require_run(path, meta, "Fortran")
        except Exception as error:
            row["fortran_error"] = _failure(error)
    return batch


def _require_run(path, prepared, implementation):
    record = _read_json(path / "run.json")
    if record["status"] != "success":
        raise ValueError(f"{implementation} run status is {record['status']}: {record.get('error', path)}")
    if any(record["case"][key] != prepared[key] for key in ("case", "case_id", "inputs")):
        raise ValueError(f"{implementation} run does not match prepared case: {path}")


def _compare(data, row):
    from .comparison import compare_saved
    from .execution import run_case

    try:
        path = run_case(data, row["name"])
        row["jax_run"] = str(path)
        meta = _read_json(Path(row["prepared"]) / "manifest.json")
        _require_run(path, meta, "JAX")
    except Exception as error:
        row["jax_error"] = _failure(error)
        return

    try:
        report = compare_saved(data, path, Path(row["fortran_run"]))
        row["comparison"] = str(report)
        thresholds = _read_json(report).get("thresholds")
        if not isinstance(thresholds, dict) or not thresholds:
            raise ValueError("Comparison has no parity thresholds")
        for metric, threshold in thresholds.items():
            if (not isfinite(threshold["limit"]) or not isfinite(threshold["observed"])
                    or type(threshold["passed"]) is not bool
                    or threshold["passed"] != (threshold["observed"] <= threshold["limit"])):
                raise ValueError(f"Invalid parity threshold: {metric}")
        failures = [metric for metric, threshold in thresholds.items() if not threshold["passed"]]
        row["failed_thresholds"] = failures
        row["status"] = "failed" if failures else "success"
    except Exception as error:
        row["comparison_error"] = _failure(error)


def run_sweep(data, *, seed, count, start=0):
    data = data.resolve(strict=True)
    output = verification_dir(data, "sweep-")
    summary = output / "summary.json"
    report = {
        "seed": seed, "generator_version": GENERATOR_VERSION, "start": start, "count": count,
        "attribution": ATTRIBUTION,
        "derived_program": "Includes results from a modified RRI implementation",
        "started_at": utc_now(),
        "cases": [],
    }
    rows = report["cases"]
    try:
        if not all(type(value) is int for value in (seed, count, start)):
            raise ValueError("Require integer seed, count, and start")
        if not (0 <= seed < 2**32 and 0 <= start < start + count <= 2**32):
            raise ValueError("Require a uint32 seed and a nonempty range of uint32 indices")
        if count > MAX_CASES:
            raise ValueError(f"Each sweep accepts at most {MAX_CASES} cases; use start to continue the range")
        rows.extend(
            {"index": index, "name": random_name(seed, index), "status": "uncompared"}
            for index in range(start, start + count)
        )
        batches = report["fortran_batches"] = []
        configured = False
        for offset in range(0, count, BATCH_SIZE):
            prepared = []
            for row in rows[offset:offset + BATCH_SIZE]:
                try:
                    _prepare(data, row)
                    prepared.append(row)
                except Exception as error:
                    row["status"] = "preparation_failed"
                    row["preparation_error"] = _failure(error)
            if not prepared:
                continue
            batch_output = output / f"batch-{offset // BATCH_SIZE + 1}"
            batch_output.mkdir()
            batches.append(_fortran(data, prepared, batch_output))
            for row in prepared:
                if "fortran_error" in row:
                    continue
                if not configured:
                    from ...runtime import configure_jax
                    configure_jax()
                    configured = True
                _compare(data, row)
    except Exception as error:
        report["error"] = _failure(error)
    except BaseException as error:
        report["error"] = _failure(error)
        raise
    finally:
        totals = {key: sum(row["status"] == key for row in rows)
                  for key in ("success", "failed", "uncompared", "preparation_failed")}
        totals["prepared"] = sum("case_id" in row for row in rows)
        totals["compared"] = totals["success"] + totals["failed"]
        report["totals"] = totals
        report["passed"] = (
            "error" not in report and not any("error" in batch for batch in report.get("fortran_batches", []))
            and totals["success"] == count and count > 0
        )
        report["finished_at"] = utc_now()
        write_json(summary, report)
    if not report["passed"]:
        raise SweepError(summary)
    return summary
