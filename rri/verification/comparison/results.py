"""Read reference hydrographs and paired snapshots."""

import numpy as np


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
