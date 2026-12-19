"""Run lifecycle tests use doubles, never a saved upstream result."""

import json
from types import SimpleNamespace

import pytest

from rri.verification import local


def test_different_source_tree_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("RRI_UPSTREAM_ROOT", str(tmp_path))
    with pytest.raises(ValueError, match="source and Makefile"):
        local.verified_source(tmp_path)


@pytest.mark.parametrize("scenario", ["pass", "mismatch", "missing", "changed", "incomplete"])
def test_local_record_distinguishes_mismatch_from_execution_error(monkeypatch, tmp_path, scenario):
    def prepare(root, source):
        (root / "fixture").write_bytes(b"input")

    def reference(root, name):
        if scenario == "missing":
            raise FileNotFoundError("Missing reference")
        if scenario == "changed":
            (root / "fixture").write_bytes(b"changed")
        return {"compiler": "test"}

    def compare(root):
        if scenario == "incomplete":
            return {}
        return {"cases": {"a": True}, "failures": ["flow"] if scenario == "mismatch" else []}

    monkeypatch.setattr(local, "verified_source", lambda data: tmp_path)
    monkeypatch.setattr(local, "probe", lambda name: SimpleNamespace(prepare=prepare, compare=compare))
    monkeypatch.setattr(local, "_run_reference", reference)
    if scenario == "pass":
        local.run(tmp_path, "river")
    else:
        exception = {"mismatch": ArithmeticError, "missing": FileNotFoundError}.get(scenario, ValueError)
        with pytest.raises(exception):
            local.run(tmp_path, "river")
    path, = tmp_path.glob("verification/local-river-*/comparison.json")
    record = json.loads(path.read_text())
    assert record["status"] == {"pass": "passed", "mismatch": "failed"}.get(scenario, "error")
    assert record["checks"] == ["R02"]
    assert bool(record.get("error")) == (record["status"] == "error")
