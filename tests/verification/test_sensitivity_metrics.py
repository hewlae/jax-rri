"""Synthetic one-cell adaptive observer streams."""

import struct

import pytest

from rri.verification.local.sensitivity_metrics import summarize


def _attempt(time, dt, ratio, retry, flow):
    stage = [3., 1., 0., flow] * 6
    return struct.pack("<30di3d", time, dt, *stage, 3., 0., 0., ratio, int(bool(retry)),
                       retry or dt, time if retry else time + dt, 0.)


def _fixture(root):
    runs = []
    for name in ("baseline", "repeat", "precise", "up"):
        precise = name == "precise"
        runs.append(dict(name=name, build="precise" if precise else "default"))
        for mode in ("record", "quiet"):
            folder = root / name / mode
            folder.mkdir(parents=True)
            (folder / "river-start.bin").write_bytes(struct.pack(
                "<6id2id2i2d", 1, 1, 1, 1, 2, 0, 2, 1, 1, 3, 1, 1, 0, 0))
            (folder / "river-geometry.bin").write_bytes(struct.pack(
                "<6i9d6i7d3i", 1, 1, 1, 1, 2, 2, *([1.] * 8), .1, *([1] * 6), 1 + precise, *([1.] * 6), 1, 1, 1))
            (folder / "river-end.bin").write_bytes(struct.pack("<4d", 6., 3., 1., 4. + precise))
            if mode == "record":
                trials = _attempt(4, 2, 2, 1, 1) + _attempt(4, 1, .5, 0, 2) + _attempt(5, 1, .5, 0, 3)
                if precise:
                    trials = _attempt(4, 2, .5, 0, 4)
                if name == "up":
                    trials = _attempt(4, 2, 3, .75, 2) + _attempt(4, .75, .5, 0, 100)
                    trials += _attempt(4.75, .75, .5, 0, 3) + _attempt(5.5, .5, .5, 0, 3)
                (folder / "river-attempts.bin").write_bytes(trials)
    return dict(runs=runs, interval_s=[4, 6], shape=[1, 1, 1, 1])


def test_matching_schedule_and_endpoint(tmp_path):
    results = summarize(tmp_path, _fixture(tmp_path))
    assert results["repeat"]["first_difference"] == {}
    precise = results["precise"]
    assert precise["geometry_changed_fields"] == ["width"]
    assert precise["first_difference"]["rejected"]["attempt"] == 1
    assert precise["paired_index_stage_flow"] is None
    assert precise["endpoint"]["mean_q"]["rmse"] == 1
    assert precise["endpoint"]["mean_q"]["max_difference_cell_1based"] == [1, 1]
    up = results["up"]
    assert up["rejections"] == 1
    assert up["first_difference"]["next_dt"]["attempt"] == 1
    assert up["first_difference"]["dt"]["attempt"] == 2
    assert up["matching_prefix"]["attempts"] == 1
    assert up["matching_prefix"]["stage_flow"]["max_abs"] == 1


@pytest.mark.parametrize("run,offset,fmt,value", [
    ("up", 16, "d", 2.),
    ("up", 24, "d", float("nan")),
    ("up", 240, "i", 2),
    ("up", 240, "i", 0),
    ("up", 244, "d", .9),
    ("repeat", 40, "d", 6.),
])
def test_invalid_attempts(tmp_path, run, offset, fmt, value):
    plan = _fixture(tmp_path)
    with (tmp_path / run / "record/river-attempts.bin").open("r+b") as stream:
        stream.seek(offset)
        stream.write(struct.pack("<" + fmt, value))
    with pytest.raises(ValueError):
        summarize(tmp_path, plan)


@pytest.mark.parametrize("file", ["up/quiet/river-end.bin", "up/record/river-attempts.bin",
                                 "precise/record/river-start.bin", "up/record/river-geometry.bin"])
def test_corrupt_controls(tmp_path, file):
    plan = _fixture(tmp_path)
    with (tmp_path / file).open("ab") as stream:
        stream.write(b"x")
    with pytest.raises(ValueError):
        summarize(tmp_path, plan)
