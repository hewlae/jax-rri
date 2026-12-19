"""Host-side JAX instrumentation for the seeded RK boundary table."""

from inspect import getsource

import jax
import jax.numpy as jnp
import numpy as np

from rri import solver
from .coupling_support import differences, replace_once


@jax.jit
def observe_control(ratio, dt):
    def supplied_trial(rhs, x, dt, *, weighted_output):
        mean = jnp.full_like(x, 2.0)
        return x, jnp.full_like(x, ratio), mean, (mean,) * 6

    ns = dict(vars(solver), cash_karp=supplied_trial)
    exec(compile(getsource(solver.integrate), "<seeded error ratio>", "exec"), ns)
    x = jnp.zeros(1, dtype=jnp.float64)
    settings = solver.Settings(1, 1, epsilon=1.0, limit=2)
    result = ns["integrate"](x, x, lambda _: (lambda v: (v, jnp.full_like(v, 7.0)), 0.0),
                             jnp.ones_like(x), jnp.float64(0), dt, 0.1, settings, river=True, trace_reach=0)
    return result[-1]


@jax.jit
def observe_rk(x, rate, dt):
    raw, clipped = [], []
    source = getsource(solver.cash_karp)
    source = replace_once(source,
        "        state = jnp.maximum(x + dt * weighted(weights, rates), 0) if weights else x\n",
        "        candidate = x + dt * weighted(weights, rates) if weights else x\n"
        "        state = jnp.maximum(candidate, 0) if weights else x\n"
        "        if weights:\n            raw.append(candidate)\n            clipped.append(state)\n")
    source = replace_once(source, "    return (\n        jnp.maximum(x + dt * weighted(FIFTH, rates), 0),\n",
        "    candidate = x + dt * weighted(FIFTH, rates)\n"
        "    final = jnp.maximum(candidate, 0)\n"
        "    raw.append(candidate)\n    clipped.append(final)\n"
        "    return (\n        final,\n")
    ns = dict(vars(solver), raw=raw, clipped=clipped)
    exec(compile(source, "<RK clamp observations>", "exec"), ns)
    rhs = lambda state: (rate, state)
    observed = ns["cash_karp"](rhs, x, dt)
    regular = solver.cash_karp(rhs, x, dt)
    return jnp.stack(raw), jnp.stack(clipped), observed[1], observed, regular


def require_finite(**arrays):
    for name, values in arrays.items():
        if not np.isfinite(np.asarray(values)).all():
            raise ValueError(f"Nonfinite RK data: {name}")


def assess(root):
    if not jax.config.jax_enable_x64:
        raise ValueError("Expected binary64 inputs")
    for name, size in [("inputs.bin", 25 * 8), ("fortran-control.bin", 9 * 40), ("fortran-stages.bin", 39 * 8)]:
        if (root / name).stat().st_size != size:
            raise ValueError(f"Unexpected record size: {name}")
    values = np.fromfile(root / "inputs.bin", dtype="<f8")
    controls = values[:18].reshape(9, 2)
    expected = np.fromfile(root / "fortran-control.bin", dtype=[
        ("ratio", "<f8"), ("dt", "<f8"), ("reject", "<i4"), ("endpoint", "<i4"),
        ("next_dt", "<f8"), ("elapsed", "<f8"),
    ])
    require_finite(inputs=values, **{f"fortran_{name}": expected[name]
                                    for name in ("ratio", "dt", "next_dt", "elapsed")})
    if not np.array_equal(controls, np.column_stack((expected["ratio"], expected["dt"]))):
        raise ValueError("The Fortran driver saw different boundary inputs")
    jax_trace = np.stack([np.asarray(observe_control(ratio, dt)) for ratio, dt in controls])
    require_finite(jax_control_trace=jax_trace)
    first, second = jax_trace[:, 0, :], jax_trace[:, 1, :]
    next_dt = differences(second[:, 1], expected["next_dt"])
    time = differences(second[:, 0], expected["elapsed"])
    checks = {
        "finite_control_and_timing": True,
        "ratio_and_start_dt_bits": controls.tobytes() == first[:, [3, 1]].tobytes(),
        "reject": bool(np.array_equal(expected["reject"], first[:, 2])),
        "endpoint_rule": bool(np.array_equal(expected["endpoint"], first[:, 11] == 7.0)),
        "next_dt_within_1e_15_s": next_dt["max_abs"] <= 1e-15,
        "elapsed_time_within_1e_15_s": time["max_abs"] <= 1e-15,
    }
    raw, clipped, error, observed, regular = observe_rk(values[18:21], values[21:24], values[24])
    native = np.fromfile(root / "fortran-stages.bin", dtype="<f8")
    require_finite(fortran_stages_and_error=native, jax_unclipped=raw, jax_clipped=clipped,
                   jax_signed_error=error)
    native_stages = native[:-3].reshape(6, 2, 3)
    fortran_first = native_stages[0]
    stage_differences = differences(clipped, native_stages[:, 1])
    error_differences = differences(error, native[-3:])
    checks.update({
        "finite_stages_and_error": True,
        "first_unclipped_signs_negative_zero_positive": np.sign(fortran_first[0]).tolist() == [-1.0, 0.0, 1.0],
        "first_unclipped_bits": np.asarray(raw)[0].tobytes() == fortran_first[0].tobytes(),
        "first_clipped_bits": np.asarray(clipped)[0].tobytes() == fortran_first[1].tobytes(),
        "all_clipped_stage_bits": stage_differences["different_bits"] == 0,
        "signed_error_volume_bits": error_differences["different_bits"] == 0,
        "stage_observer_bitwise_equal": all(np.asarray(a).tobytes() == np.asarray(b).tobytes()
            for a, b in zip(jax.tree.leaves(observed), jax.tree.leaves(regular), strict=True)),
    })
    report = {"checks": checks, "cases": [{"ratio": row["ratio"], "dt_s": row["dt"],
              "fortran_rejected": bool(row["reject"]), "jax_rejected": bool(j[2]),
              "fortran_uses_end_flow": bool(row["endpoint"]), "jax_uses_end_flow": bool(j[11] == 7)}
              for row, j in zip(expected, first, strict=True)],
              "next_dt_s": next_dt, "elapsed_time_s": time, "first_fortran_unclipped_m3": fortran_first[0].tolist(),
              "first_fortran_clipped_m3": fortran_first[1].tolist(),
              "all_stage_volume_differences_m3": stage_differences,
              "signed_error_volume_differences_m3": error_differences,
              "failures": [name for name, passed in checks.items() if not passed]}
    np.savez(root / "comparison.npz", fortran_control=expected, jax_trace=jax_trace,
             fortran_stages=native_stages, jax_unclipped=raw, jax_clipped=clipped,
             fortran_signed_error=native[-3:], jax_signed_error=error)
    return report
