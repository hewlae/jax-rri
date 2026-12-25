"""Check discharge accounting and rainfall unit conversion."""

from pathlib import Path
import shutil
import tempfile

import jax.numpy as jnp
import numpy as np

from ...casefiles import Control
from ...domain import load_case
from ...solver import Settings, incident_sum, integrate, river_rates, river_storage_area


def verify_reach_accounting(case):
    graph = case.graph
    initial = jnp.asarray(river_storage_area(graph) * np.where(graph.river_outlet, 0.0, 0.15))
    start = jnp.float64(0.0)
    interval = 60

    def rhs(_):
        return lambda volume: river_rates(volume, case.params, graph), 0.0

    errors = {}
    for average in ("legacy", "runge-kutta"):
        settings = Settings(interval, 5, epsilon=1e-5, absolute_error=True, river_average=average)
        volume, flux, exhausted, _, _ = integrate(
            initial, jnp.zeros_like(initial), rhs, river_storage_area(graph), start, 5.0, 0.1, settings, river=True,
        )
        reconstructed = initial + incident_sum(flux[graph.river.source], graph.river, initial.size)
        error = float(jnp.max(jnp.abs(volume - reconstructed)))
        if bool(exhausted) or not np.isfinite(error):
            raise ArithmeticError("Invalid river discharge accounting test")
        errors[average] = error
    return {
        "duration_s": interval, "max_per_reach_volume_residual_m3": errors,
        "absolute_tolerance_m3": 1e-10, "passed": errors["runge-kutta"] < 1e-10,
    }


def verify_rain_conversion(prepared, case):
    rain_mmh = (0.0, 0.042, 0.167, 2.167, 8.333)
    # Saved binary64 input rates in Solo30s frames 1 and 2 from reference ifx.
    expected = np.array((0.0, 1.1666666666666667e-08, 4.6388888888888885e-08,
                         6.019444444444443e-07, 2.314722222222222e-06))
    times = (0, case.dt, 2 * case.dt, 3 * case.dt, case.steps * case.dt)
    with tempfile.TemporaryDirectory(prefix="rri-rain-conversion-") as temporary:
        fixture = Path(temporary) / "input"
        shutil.copytree(prepared, fixture)
        Control(fixture).file(3).write_text("".join(
            f"{time} 1 1\n{value}\n" for time, value in zip(times, rain_mmh, strict=True)
        ))
        forcing = load_case(fixture).forcing
    actual = forcing.rain
    different = np.count_nonzero(actual.view(np.uint64) != expected.view(np.uint64)[:, None], axis=1)
    return {
        "source_mm_per_hour": list(rain_mmh), "recorded_fortran_mps": expected.tolist(),
        "jax_mps": actual[:, 0].tolist(), "different_cells_by_frame": different.tolist(),
        "passed": bool(np.array_equal(forcing.times, times) and not np.any(different)),
    }
