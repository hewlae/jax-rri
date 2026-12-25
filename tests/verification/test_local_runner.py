"""Run lifecycle tests use doubles, never a saved upstream result."""

import json
from pathlib import Path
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


def test_published_checks_are_registered_once_and_have_instructions():
    docs = Path(__file__).resolve().parents[2] / "docs"
    guide = (docs / "reproduction.md").read_text()
    expected = {
        "R02", "R03", "G02", "S01", "S02", "S03", "S04", "I01", "X01", "X02",
        "F01", "T03", "T04-evidence", "T05", "T05-shared", "G-minimum", "A-hydraulic",
    }
    listed = [check for group in local.PROBES.values() for check in group]
    assert sorted(listed) == sorted(expected)
    for name, checks in local.PROBES.items():
        module = local.probe(name)
        assert all(callable(getattr(module, entry)) for entry in ("prepare", "run_ifx", "compare"))
        link = f"verification/{name}.md"
        assert f"]({link})" in guide
        detail = (docs / link).read_text()
        assert f"rri-verify local {name}" in detail
        assert all(check in detail for check in checks)


def test_scope_matrix_covers_each_local_check_once():
    overview = Path(__file__).resolve().parents[2] / "docs/verification/README.md"
    rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in overview.read_text().splitlines() if line.startswith("|")
    ]
    for checks in local.PROBES.values():
        for check in checks:
            matches = [row for row in rows if row[0].startswith(f"[{check} ")]
            assert len(matches) == 1, f"Expected one scope row for {check}"
            levels = matches[0][1:]
            assert len(levels) == 4 and "●" in levels and set(levels) <= {"", "●"}, check
