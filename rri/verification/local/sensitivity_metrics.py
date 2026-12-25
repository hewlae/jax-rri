"""Controlled comparisons of adaptive river runs at a common endpoint."""

import numpy as np

from .basin_comparison import read_attempts, read_geometry
from .coupling_support import differences, read


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def endpoint_differences(baseline, candidate, coords):
    """Compare rows in native endpoint order, with paired one-based cells."""
    result = {}
    for key, a, b in zip(("volume", "depth", "mean_q"), baseline, candidate, strict=True):
        _require(np.shape(a) == np.shape(b) == (len(coords),), "Invalid endpoint shape")
        stats = differences(a, b, coords)
        stats["baseline"] = stats.pop("jax")
        stats["candidate"] = stats.pop("fortran")
        result[key] = stats
    return result


def _same(a, b):
    _require(a.read_bytes() == b.read_bytes(), f"Control differs: {b}")


def _finite(values, path):
    _require(all(np.isfinite(v).all() for v in values), f"Nonfinite data: {path}")


def _initial(path, geometry, interval):
    ny, nx = geometry["shape"]
    rivers, slopes = geometry["river_coords"], geometry["slope_coords"]
    with path.open("rb") as stream:
        header = read(stream, 6, "<i4")
        dt, = read(stream, 1)
        river = read(stream, len(rivers), "2<i4,<f8")
        slope = read(stream, len(slopes), "2<i4,2<f8")
        _require(not stream.read(1) and np.array_equal(header, [
            nx, ny, len(rivers), len(slopes), interval[0] // geometry["dt"], 0,
        ]) and dt == geometry["river_dt"] and np.array_equal(river["f0"], rivers)
            and np.array_equal(slope["f0"], slopes), f"Invalid start: {path}")
        _finite((river["f1"], slope["f1"]), path)
        return river["f1"]


def _trials(path, n, interval, initial, geometry):
    rows = read_attempts(path, n)
    minimum = geometry["nominal_minimum"]
    proposed = geometry["river_dt"]
    time, end = interval
    for index, row in enumerate(rows):
        _finite(row.values(), path)
        dt, reject = row["dt"], row["rejected"]
        _require(time < end and row["time"] == time and 0 < dt == min(proposed, end - time)
                 and row["stage"][0, 0].tobytes() == initial.tobytes()
                 and reject == (row["ratio"] > 1 and dt > minimum)
                 and (0 < row["next_dt"] < dt if reject else row["next_dt"] == dt)
                 and row["next_time"] == (time if reject else time + dt),
                 f"Invalid attempt {index + 1}: {path}")
        if reject:
            proposed = row["next_dt"]
        else:
            initial = row["volume"]
        time = row["next_time"]
    _require(time == end, f"Incomplete interval: {path}")
    return rows


def _compare(reference, rows):
    first = {}
    prefix = 0
    peak = paired = None
    for i, (a, b) in enumerate(zip(reference, rows), 1):
        for key in ("time", "dt", "ratio", "rejected", "next_dt"):
            if key not in first and a[key] != b[key]:
                first[key] = dict(attempt=i, baseline=a[key], candidate=b[key])
        if "time" in first or ("rejected" in first and first["rejected"]["attempt"] < i):
            continue
        delta = np.abs(a["stage"][:, 3] - b["stage"][:, 3])
        stage, reach = np.unravel_index(delta.argmax(), delta.shape)
        if paired is None or delta[stage, reach] > paired["max_abs"]:
            paired = dict(max_abs=float(delta[stage, reach]), attempt=i, stage=int(stage + 1),
                          reach_1based=int(reach + 1))
        if "dt" not in first:
            prefix, peak = i, paired
    paired_ok = len(reference) == len(rows) and not {"time", "rejected"} & first.keys()
    return dict(paired_index_stage_flow=paired if paired_ok else None,
                attempts=len(rows), rejections=sum(r["rejected"] for r in rows),
                first_difference=first, matching_prefix=dict(attempts=prefix, stage_flow=peak))


def summarize(root, plan):
    """Report each perturbation against the baseline after checking controls."""
    builds = {run["name"]: run["build"] for run in plan["runs"]}
    _require(len(builds) == len(plan["runs"]) and builds.get("baseline") == builds.get("repeat") == "default"
             and builds.get("precise") == "precise" and set(builds.values()) <= {"default", "precise"},
             "Missing or duplicate controls")
    base = root / "baseline/record"
    geometry = read_geometry(base / "river-geometry.bin", tuple(plan["shape"]))
    interval = plan["interval_s"]
    _require(geometry["dt"] == interval[1] - interval[0] > 0 and interval[0] % geometry["dt"] == 0,
             "Invalid interval")
    coords = geometry["river_coords"]
    result = {}
    for name in ("baseline", *(k for k in builds if k != "baseline")):
        record, quiet = root / name / "record", root / name / "quiet"
        for file in ("river-start.bin", "river-geometry.bin", "river-end.bin"):
            _same(record / file, quiet / file)
        if name in ("repeat", "precise"):
            _same(base / "river-start.bin", record / "river-start.bin")
        if builds[name] == "default":
            _same(base / "river-geometry.bin", record / "river-geometry.bin")
        if name == "repeat":
            _same(base / "river-end.bin", record / "river-end.bin")
            _same(base / "river-attempts.bin", record / "river-attempts.bin")
        native = read_geometry(record / "river-geometry.bin", tuple(plan["shape"]))
        _finite(native.values(), record)
        changed = [k for k in native if np.asarray(native[k]).tobytes() != np.asarray(geometry[k]).tobytes()]
        _require(not {"river_coords", "slope_coords", "dt", "river_dt"}.intersection(changed),
                 f"Grid or schedule changed: {name}")
        with (record / "river-end.bin").open("rb") as stream:
            time, = read(stream, 1)
            endpoint = read(stream, 3 * len(coords)).reshape(3, -1)
            _require(time == interval[1] and not stream.read(1), f"Invalid endpoint: {name}")
        initial = _initial(record / "river-start.bin", native, interval)
        rows = _trials(record / "river-attempts.bin", len(coords), interval, initial, native)
        _require(rows[-1]["volume"].tobytes() == endpoint[0].tobytes(), f"Final volume differs: {name}")
        if name == "baseline":
            reference, original = rows, endpoint
        result[name] = dict(**_compare(reference, rows), geometry_changed_fields=changed,
                            endpoint=endpoint_differences(original, endpoint, coords))
    return result
