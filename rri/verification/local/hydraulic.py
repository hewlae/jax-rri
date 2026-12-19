"""Elementwise hydraulic tolerances and observation helpers for host-side comparisons."""

import jax
import numpy as np

from .coupling_support import replace_once

LIMITS = {
    "depth": {
        "unit": "m",
        "absolute": 1e-09,
        "relative": 1e-08
    },
    "volume": {
        "unit": "m3",
        "absolute": 1e-09,
        "relative": 1e-08,
        "absolute_scale": "local_reference_area_m2"
    },
    "flow": {
        "unit": "m3/s",
        "absolute": 1e-08,
        "relative": 1e-08
    },
    "net_rate": {
        "unit": "m3/s",
        "absolute": 5e-08,
        "relative": 1e-08
    },
    "depth_error": {
        "unit": "m",
        "absolute": 1e-10,
        "relative": 1e-06
    },
    "volume_error": {
        "unit": "m3",
        "absolute": 1e-10,
        "relative": 1e-06,
        "absolute_scale": "local_reference_area_m2"
    },
    "ratio": {
        "unit": "1",
        "absolute": 1e-08,
        "relative": 1e-06
    },
    "time": {
        "unit": "s",
        "absolute": 1e-09,
        "relative": 1e-10
    },
    "rain_rate": {
        "unit": "m/s",
        "absolute": 0,
        "relative": 0,
        "bitwise": True
    },
    "total": {
        "unit": "m3",
        "absolute": 1e-06,
        "relative": 1e-08
    },
    "balance": {
        "unit": "m3",
        "absolute": 1e-06,
        "relative": 0
    }
}
TRIAL_FIELDS = ("volume", "time", "dt", "updated_volume", "ratio", "reject", "next_dt", "next_time", "flow")


def capture_control(source, *, location=False):
    marker = "        if trace_reach is not None:\n"
    callback = """\
        jax.debug.callback(log_trial, river, values, time, dt, updated, depth_ratio, reject,
                           jnp.where(reject, new_proposed, dt), jnp.where(reject, time, new_time), aux, ordered=True)
"""
    if location:
        callback = callback.replace("aux, ordered=True)",
                                    "aux, jnp.argmax(jnp.abs(error) if settings.absolute_error else error) + 1,\n"
                                    "                           ordered=True)")
    return replace_once(source, marker, callback + marker)


def trace_trials(log, *, location=False):
    fields = (*TRIAL_FIELDS, "maxloc") if location else TRIAL_FIELDS

    def receive(river, *values):
        log[bool(river)].append(dict(zip(fields, map(np.asarray, values), strict=True)))
    return receive


def bitwise_tree(a, b):
    return all(np.asarray(x).tobytes() == np.asarray(y).tobytes()
               for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True))


class Gates:
    def __init__(self, output):
        self.output = output
        self.results = {}
        self.arrays = {}
        self.observations = {}

    def equal(self, label, actual, expected, *, coords=None):
        self.compare(label, actual, expected, None, coords=coords)

    def require(self, label, check):
        self.equal(label, bool(check), True)

    def compare(self, label, actual, expected, kind, *, coords=None, area=None):
        spec = LIMITS[kind] if kind is not None else {"absolute": 0, "relative": 0}
        a, f = np.asarray(actual, dtype="<f8"), np.asarray(expected, dtype="<f8")
        self.arrays[f"{label}_jax"], self.arrays[f"{label}_fortran"] = a, f
        if a.shape != f.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(f).all():
            self.results[label] = {"passed": False, "reason": "shape mismatch, empty comparison, or nonfinite value",
                                   "jax_shape": a.shape, "fortran_shape": f.shape,
                                   "jax_nonfinite_indices_0based": np.argwhere(~np.isfinite(a)).tolist(),
                                   "fortran_nonfinite_indices_0based": np.argwhere(~np.isfinite(f)).tolist()}
            return
        if (area is None) != ("absolute_scale" not in spec):
            raise ValueError(f"Wrong absolute tolerance scale for {label}")
        absolute = spec["absolute"] if area is None else spec["absolute"] * np.asarray(area)
        allowed = np.maximum(absolute, spec["relative"] * np.abs(f))
        if not np.isfinite(allowed).all() or np.any(allowed < 0) or (
            area is not None and np.any(np.asarray(area) <= 0)
        ):
            raise ValueError(f"Invalid local tolerance for {label}")
        delta = np.abs(a - f)
        unequal = delta > allowed
        if spec.get("bitwise"):
            unequal |= a.view("<u8") != f.view("<u8")
        if kind == "flow":
            unequal |= (np.abs(f) > absolute) & (np.sign(a) != np.sign(f))
        normalized = np.zeros_like(delta)
        np.divide(delta, allowed, out=normalized, where=allowed > 0)

        def point(index):
            allowed_value = np.broadcast_to(allowed, f.shape)[index]
            return {
                "index_1based": [int(i) + 1 for i in index],
                "cell_1based": None if coords is None else np.asarray(coords[index[-1]]).tolist(),
                "jax": float(a[index]), "fortran": float(f[index]), "absolute_difference": float(delta[index]),
                "allowed": float(allowed_value), "ratio": float(normalized[index]) if allowed_value > 0 else None,
            }

        failed = np.argwhere(unequal)
        first = tuple(failed[0]) if len(failed) else None
        mask = np.uint64(1 << 63)
        def ordered(values):
            bits = values.view("<u8")
            return np.where(bits & mask, ~bits, bits ^ mask)
        a_order, f_order = ordered(a), ordered(f)
        ulps = np.maximum(a_order, f_order) - np.minimum(a_order, f_order)
        self.results[label] = {
            "passed": not bool(len(failed)), "count": a.size, "limit": kind, "unit": spec.get("unit"),
            "different_bits": int(np.count_nonzero(a.view("<u8") != f.view("<u8"))),
            "maximum_ulp_distance": int(ulps.max()),
            "failed_count": len(failed), "all_failed_indices_1based": (failed + 1).tolist(),
            "first_failure": None if first is None else point(first),
            "max_absolute": point(np.unravel_index(delta.argmax(), delta.shape)),
            "max_normalized": point(np.unravel_index(normalized.argmax(), normalized.shape))
            if np.any(allowed > 0) else None,
        }

    def finish(self):
        if not self.results:
            raise ValueError("Expected hydraulic checks")
        failures = [label for label, row in self.results.items() if not row["passed"]]
        with (self.output / "comparison-arrays.npz").open("xb") as stream:
            np.savez_compressed(stream, **self.arrays)
        return {"thresholds": LIMITS, "checks": self.results, "failures": failures,
                "observations": self.observations}


def river_trials(gates, label, got, ref, t0, minimum):
    fields = {"time": "time", "dt": "time", "ratio": "ratio", "next_dt": "time", "next_time": "time"}
    for field, kind in fields.items():
        origin = t0 if field in ("time", "next_time") else 0
        gates.compare(f"{label}_{field}", [row[field] - origin for row in got],
                      [row[field] - origin for row in ref], kind)
    gates.equal(f"{label}_reject", [row["reject"] for row in got], [row["rejected"] for row in ref])
    got_dt = np.array([row["dt"] for row in got])
    f_dt = np.array([row["dt"] for row in ref])
    gates.equal(f"{label}_source_is_endpoint", got_dt == minimum, f_dt == minimum)
    gates.equal(f"{label}_below_floor", got_dt < minimum, f_dt < minimum)
    gates.require(f"{label}_no_advance_on_reject", all(row["time"] == row["next_time"] for row in got if row["reject"]))


def outer_controls(rows):
    return [dict(time=time, dt=dt, ratio=ratio, rejected=bool(reject), next_dt=next_dt, next_time=next_time,
                 stages=stages, volume=end, flow=six / (6 * dt))
            for _, time, dt, ratio, reject, next_dt, next_time, stages, end, six in rows]
