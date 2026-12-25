"""Host-side sensitivity design and provenance checks."""

import json

import numpy as np
import pytest

from rri.casefiles import inventory, sha256_file
from rri.verification.local import SOURCE_SHA256, basin, sensitivity


def _state():
    coords = np.array([(106, 155), basin.HOTSPOT, *[(1, i) for i in range(1, 9)], (9, 9), (8, 8)])
    volume = np.array([3., 4., 1., 2., 5., 6., 7., 8., 9., 10., 0., 11.])
    routed = np.arange(len(volume) - 1)
    return volume, coords, routed


def test_variants_are_deterministic_and_isolated():
    volume, coords, routed = _state()
    original = volume.copy()
    variants = list(sensitivity._variants(volume, coords, routed))
    again = list(sensitivity._variants(volume, coords, routed[::-1]))
    assert len(variants) == 21
    for (spec, candidate), (other_spec, other) in zip(variants, again, strict=True):
        assert spec == other_spec
        np.testing.assert_array_equal(candidate, other)
        if spec["name"] in ("baseline", "repeat", "precise"):
            np.testing.assert_array_equal(candidate, original)
            continue
        changed = np.flatnonzero(candidate != original)
        assert len(changed) == spec["changed_cells"]
        assert 10 not in changed  # dry reach
        assert 11 not in changed  # outlet, excluded from routed reaches
        if spec["name"].startswith("all-"):
            np.testing.assert_array_equal(changed, np.arange(10))
        else:
            assert len(changed) == 1
            np.testing.assert_array_equal(coords[changed[0]], spec["cell_1based"])
        direction = np.inf if spec["direction"] == "up" else -np.inf
        np.testing.assert_array_equal(candidate[changed], np.nextafter(original[changed], direction))
        assert not np.shares_memory(candidate, volume)
    np.testing.assert_array_equal(volume, original)
    assert variants[3][0]["cell_1based"] == [106, 155]
    assert variants[5][0]["cell_1based"] == list(basin.HOTSPOT)


def test_variants_reject_missing_sites_and_insufficient_wet_reaches():
    volume, coords, routed = _state()
    with pytest.raises(ValueError, match="Expected a wet routed cell"):
        list(sensitivity._variants(volume, coords, routed[1:]))
    with pytest.raises(ValueError, match="Too few wet reaches"):
        list(sensitivity._variants(volume, coords, routed[:7]))


def _parent(tmp_path, status):
    parent = tmp_path / "parent"
    official = tmp_path / "official"
    parent.mkdir()
    official.mkdir()
    (official / "input").write_text("synthetic")
    driver = tmp_path / "driver.f90"
    driver.write_text("synthetic driver")
    (parent / "shared-state.npz").write_bytes(b"synthetic state")
    meta = dict(case="solo30s", completed_before_window=basin.COMPLETED_STEPS,
                official_inputs=inventory(official), shared_state_sha256=sha256_file(parent / "shared-state.npz"))
    (parent / "basin-inputs.json").write_text(json.dumps(meta))
    files = {name: sha256_file(driver if name == "basin-probe.f90" else parent / name)
             for name in ("shared-state.npz", "basin-inputs.json", "basin-probe.f90")}
    ref = dict(source_sha256=SOURCE_SHA256, files=files)
    (parent / "reference.json").write_text(json.dumps(ref))
    report = dict(probe="basin", checks=["A-hydraulic"], status=status,
                  reference_version=sensitivity.VERSION, reference=ref, inputs=files)
    (parent / "comparison.json").write_text(json.dumps(report))
    return parent, official, driver, report


@pytest.mark.parametrize("status", ["passed", "failed"])
def test_check_parent_accepts_completed_comparisons(tmp_path, status):
    parent, official, driver, _ = _parent(tmp_path, status)
    assert sensitivity._check_parent(parent, official, driver)["case"] == "solo30s"


@pytest.mark.parametrize("status", ["running", "error"])
def test_check_parent_rejects_incomplete_comparisons(tmp_path, status):
    parent, official, driver, _ = _parent(tmp_path, status)
    with pytest.raises(ValueError):
        sensitivity._check_parent(parent, official, driver)


@pytest.mark.parametrize("changed", ["source", "official", "state", "driver"])
def test_check_parent_rejects_changed_inputs(tmp_path, changed):
    parent, official, driver, report = _parent(tmp_path, "passed")
    if changed == "source":
        report["reference"]["source_sha256"] = "wrong"
        (parent / "reference.json").write_text(json.dumps(report["reference"]))
        (parent / "comparison.json").write_text(json.dumps(report))
    elif changed == "official":
        (official / "input").write_text("changed")
    elif changed == "state":
        (parent / "shared-state.npz").write_bytes(b"changed")
    else:
        driver.write_text("changed")
    with pytest.raises(ValueError):
        sensitivity._check_parent(parent, official, driver)


def test_run_persists_error_on_launch_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(sensitivity, "verification_dir", lambda data, prefix: tmp_path)
    monkeypatch.setattr(sensitivity, "runtime_metadata", lambda: {})
    monkeypatch.setattr(sensitivity, "package_files", lambda: {})
    monkeypatch.setattr(sensitivity, "fingerprint", lambda files: "synthetic")

    def broken_source(data):
        raise ValueError("source unavailable")

    monkeypatch.setattr(sensitivity, "verified_source", broken_source)
    with pytest.raises(ValueError, match="source unavailable"):
        sensitivity.run(tmp_path, tmp_path / "parent")
    report = json.loads((tmp_path / "comparison.json").read_text())
    assert report["status"] == "error"
    assert report["error"] == "source unavailable"
    assert report["finished_at"]
