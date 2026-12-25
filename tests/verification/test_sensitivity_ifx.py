import json

import pytest

from rri.casefiles import sha256_file, write_json
from rri.verification.local import SOURCE_SHA256, __main__ as runner


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    root = tmp_path / "verification/local-sensitivity-test"
    root.mkdir(parents=True)
    (root / "basin-probe.f90").touch()
    (root / "ifx.log").touch()
    (root / "comparison.json").touch()
    runs = []
    for name, build in (("baseline", "default"), ("repeat", "default"), ("precise", "precise")):
        runs.append({"name": name, "build": build})
        for mode in ("record", "quiet"):
            work = root / name / mode
            (work / "out").mkdir(parents=True)
            (work / "river-start.bin").touch()
    write_json(root / "plan.json", {"runs": runs})
    monkeypatch.setattr(runner, "require_data", lambda ifx: tmp_path)
    monkeypatch.setattr(runner, "verified_source", lambda data: data)
    monkeypatch.setenv("RRI_IMAGE_ID", "test")
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *a, **kw: "ifx test")
    return root


def test_paired_execution(prepared, monkeypatch):
    builds, calls = [], []

    def objects(data, source, build):
        builds.append(build["flags"])
        compiled = data / f"objects-{len(builds)}"
        compiled.mkdir()
        (compiled / "RRI.o").touch()
        (compiled / "other.o").touch()
        return compiled

    def execute(command, *, cwd, stdout, stderr, check):
        assert runner.os.environ["OMP_NUM_THREADS"] == "1"
        if command[0] == "ifx":
            output = cwd / command[command.index("-o") + 1]
            output.write_text(cwd.name)
            flags = builds[-1].split()
            assert command[1:1 + len(flags)] == flags
            if "-c" not in command:
                assert command[-1].name == "other.o"
                assert all(path.name != "RRI.o" for path in command if hasattr(path, "name"))
        else:
            calls.append((cwd.parent.name, command[1], command[0]))
            if command[1] == "record":
                (cwd / "river-attempts.bin").touch()

    monkeypatch.setattr(runner, "build_objects", objects)
    monkeypatch.setattr(runner.subprocess, "run", execute)
    runner.main("sensitivity", prepared)
    assert builds == ["-O3 -qopenmp", "-O3 -qopenmp -fp-model precise"]
    assert calls == [
        (name, observer, prepared / f"build-{build}" / "basin-probe")
        for name, build in (("baseline", "default"), ("repeat", "default"), ("precise", "precise"))
        for observer in ("record", "quiet")
    ]
    report = json.loads((prepared / "reference.json").read_text())
    assert report["source_sha256"] == SOURCE_SHA256
    assert "ifx.log" not in report["files"] and "comparison.json" not in report["files"]
    assert "baseline/quiet/ifx.log" in report["files"]
    for key, flags in zip(("default", "precise"), builds, strict=True):
        meta = report["builds"][key]
        assert meta["flags"] == flags and meta["omp_threads"] == 1
        assert meta["executable_sha256"] == sha256_file(prepared / f"build-{key}" / "basin-probe")


@pytest.mark.parametrize("name", ["../escape", "/outside", "baseline"])
def test_invalid_plan(prepared, name):
    write_json(prepared / "plan.json", {"runs": [{"name": name, "build": "default"}] * 2})
    with pytest.raises(ValueError, match="Invalid sensitivity run"):
        runner.main("sensitivity", prepared)


def test_changed_start(prepared):
    (prepared / "baseline/quiet/river-start.bin").write_bytes(b"changed")
    with pytest.raises(ValueError, match="inconsistent sensitivity inputs"):
        runner.main("sensitivity", prepared)
