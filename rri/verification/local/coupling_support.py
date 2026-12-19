"""Binary comparison and source instrumentation for coupling probes."""
import numpy as np


def instrument(source, target, before):
    """Insert observations at 1-based lines of the verified source version."""
    lines = source.read_bytes().splitlines(keepends=True)
    if any(number < 1 or number > len(lines) for number in before):
        raise ValueError(f"Invalid instrumentation line for {source.name}")
    with target.open("wb") as stream:
        for number, line in enumerate(lines, 1):
            if number in before:
                stream.write(before[number].encode("ascii"))
            stream.write(line)


def read(stream, count, dtype="<f8"):
    values = np.fromfile(stream, dtype=dtype, count=count)
    if len(values) != count:
        raise ValueError(f"Truncated stream: {stream.name}")
    return values


def differences(a, b, coords=None):
    a = np.asarray(a, dtype="<f8").flatten()
    b = np.asarray(b, dtype="<f8").flatten()
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite values or incompatible comparison shapes")
    unequal = np.count_nonzero(a.view("<u8") != b.view("<u8"))
    delta = a - b
    i = int(np.argmax(np.abs(delta)))
    scale = max(abs(a[i]), abs(b[i]))
    return {
        "count": len(a), "different_bits": int(unequal), "different_values": int(np.count_nonzero(delta)),
        "max_abs": float(abs(delta[i])), "rmse": float(np.sqrt(np.mean(delta**2))),
        "max_difference_cell_1based": None if coords is None else coords[i].tolist(),
        "jax": float(a[i]), "fortran": float(b[i]),
        "relative_at_max_absolute_difference": float(abs(delta[i]) / scale) if scale else None,
    }


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Expected one JAX observation anchor: {before!r}")
    return source.replace(before, after, 1)
