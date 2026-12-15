"""Readers and error metrics shared by reference comparisons."""

import numpy as np


def metrics(actual, expected):
    if actual.shape != expected.shape or not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError(f"Invalid comparison arrays ({actual.shape} and {expected.shape})")
    error = actual - expected
    return {
        "count": int(error.size),
        "max_abs": float(np.max(np.abs(error), initial=0)),
        "rmse": float(np.sqrt(np.mean(error ** 2))) if error.size else 0.0,
        "mean_abs": float(np.mean(np.abs(error))) if error.size else 0.0,
        "reference_peak_abs": float(np.max(np.abs(expected), initial=0)),
        "actual_peak_abs": float(np.max(np.abs(actual), initial=0)),
    }


def summarize_snapshots(rows, key):
    values = [row[key] for row in rows]
    count = sum(item["count"] for item in values)
    return {
        "count": count,
        "max_abs": max(item["max_abs"] for item in values),
        "rmse": float(np.sqrt(sum(item["count"] * item["rmse"] ** 2 for item in values) / count)) if count else 0,
        "mean_abs": sum(item["count"] * item["mean_abs"] for item in values) / count if count else 0.0,
        "reference_peak_abs": max(item["reference_peak_abs"] for item in values),
        "actual_peak_abs": max(item["actual_peak_abs"] for item in values),
    }


def load_hydro(path, times):
    data = np.loadtxt(path, ndmin=2)
    if not np.array_equal(data[:, 0], times):
        raise ValueError(f"Fortran and JAX hydrograph timestamps disagree: {path}")
    return data[:, 1:]


def load_snapshot(jax_run, work, index, step):
    fields = ("hs", "hr", "qr")
    with np.load(jax_run / f"snapshot-{index:06d}.npz", allow_pickle=False) as result:
        if result["step"].item() != step:
            raise ValueError("Snapshot timestamp does not match case schedule")
        actual = {key: result[key] for key in fields}
    expected = {
        key: np.loadtxt(work / "out" / f"{key}_{index:06d}.out", ndmin=2)
        for key in fields
    }
    return actual, expected
