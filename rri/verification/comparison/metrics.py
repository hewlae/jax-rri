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
