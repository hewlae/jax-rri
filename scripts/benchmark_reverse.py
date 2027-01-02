"""Compare reverse-mode attempt limits on the same synthetic hydrograph.

JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --locked python scripts/benchmark_reverse.py
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rri.research import prepare
from rri.verification.cases.synthetic import write_coupled_basin

REPEATS = 5


class Result(NamedTuple):
    value: float
    times: np.ndarray
    flow: np.ndarray
    river: int
    slope: int
    derivative: np.ndarray


def objective(model):
    start = model.start()
    base = model.default_inputs
    west = model.slope_cells[:, 1] <= 2

    def loss(factors):
        scale = jnp.where(west, factors[0], factors[1])
        inputs = base.replace(slope_n=base.slope_n * scale)
        window = model.run(start, inputs, steps=model.steps)
        flow = window.discharge[:, 0]
        value = jnp.mean((flow / 0.1 - 1) ** 2)
        end = window.end
        return value, (end.status, window.time_seconds, flow,
                       end.max_river_attempts, end.max_slope_attempts)

    return loss


def summed_loss(model):
    evaluate = jax.vmap(objective(model))

    def total(candidates):
        values, aux = evaluate(candidates)
        return values.sum(), aux

    return total


def measure(label, function, *args):
    started = perf_counter()
    compiled = jax.jit(function).lower(*args).compile()
    compile_seconds = perf_counter() - started
    memory = compiled.memory_analysis()
    temporary = memory.temp_size_in_bytes if memory is not None else None

    durations = []
    for i in range(REPEATS + 1):
        started = perf_counter()
        (value, aux), derivative = jax.block_until_ready(compiled(*args))
        elapsed = perf_counter() - started
        status, times, flow, river, slope = aux
        status.check(value, flow, derivative)
        result = jax.device_get(Result(value, times, flow, river, slope, derivative))
        if i == 0:
            reference = result
            continue
        durations.append(elapsed)
        for actual, expected in zip(result, reference, strict=True):
            np.testing.assert_array_equal(actual, expected)
    print(f"{label}  compile_s={compile_seconds:.4f}  temp_bytes={temporary}  "
          f"mean_s={np.mean(durations):.6f}  runs_s={durations}")
    print(f"  ok  max_river_attempts={river}  max_slope_attempts={slope}  "
          f"loss={value}  derivative={result.derivative.tolist()}", flush=True)
    return result


def compare(name, actual, expected):
    print(f"  {name} max_abs_diff={np.max(np.abs(actual - expected)):.3g}")
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-12)


def check_forward(result, reference):
    np.testing.assert_array_equal(result.times, reference.times)
    np.testing.assert_array_equal(result.river, reference.river)
    np.testing.assert_array_equal(result.slope, reference.slope)
    compare("flow", result.flow, reference.flow)
    compare("loss", result.value, reference.value)


def main():
    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise RuntimeError("Set JAX_PLATFORMS=cpu JAX_ENABLE_X64=1")
    print("原RRIの著作権は土木研究所（ICHARM）にあります。改変版JAX-RRIによる計算結果です。")
    with TemporaryDirectory() as directory:
        control = write_coupled_basin(Path(directory))
        model = prepare(control, gauges=["downstream"])

    factors = jnp.array([1.1, 0.9])
    direction = jnp.array([1.0, -0.5])
    loss = objective(model)

    def tangent(x, v):
        value, dot, aux = jax.jvp(loss, (x,), (v,), has_aux=True)
        return (value, aux), dot

    print(f"JAX {jax.__version__}  CPU float64  steps={model.steps}")
    pilot = measure("forward", lambda x: (loss(x), jnp.zeros(0)), factors)
    print(f"time_seconds={pilot.times.tolist()}  discharge_m3_s={pilot.flow.tolist()}")
    jvp = measure("jvp", tangent, factors, direction)
    check_forward(jvp, pilot)

    reference = batch_reference = None
    candidates = jnp.stack((factors, factors * 1.1))
    for limit in (32, model.settings.limit):
        reverse = model.with_settings(enable_reverse=True, limit=limit)
        bounded = objective(reverse)
        forward = measure(f"forward enable_reverse=True limit={limit}",
                          lambda x: (bounded(x), jnp.zeros(0)), factors)
        check_forward(forward, pilot)
        grad = jax.value_and_grad(bounded, has_aux=True)
        result = measure(f"value_and_grad limit={limit}", grad, factors)
        check_forward(result, pilot)
        compare("directional derivative", result.derivative @ np.asarray(direction), jvp.derivative)
        batch_grad = jax.value_and_grad(summed_loss(reverse), has_aux=True)
        batch = measure(f"batched value_and_grad limit={limit}", batch_grad, candidates)
        compare("first flow", batch.flow[0], result.flow)
        compare("first gradient", batch.derivative[0], result.derivative)
        if reference is not None:
            compare("gradient", result.derivative, reference.derivative)
            check_forward(batch, batch_reference)
            compare("batched gradient", batch.derivative, batch_reference.derivative)
        reference, batch_reference = result, batch


if __name__ == "__main__":
    main()
