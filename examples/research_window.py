"""Differentiate with respect to regional roughness or initial river depth."""

from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp

from rri.research import prepare
from rri.verification.cases.synthetic import write_coupled_basin


def main():
    print("原RRIの著作権は土木研究所（ICHARM）にあります。改変版JAX-RRIによる計算結果です。")
    with TemporaryDirectory() as directory:
        control = write_coupled_basin(Path(directory))
        model = prepare(control, gauges=["downstream"], limit=32)

    roughness_forecast(model)
    initial_depth_forecast(model)


def roughness_forecast(model):
    # A fixed 30-minute warm-up. Compare both regions over the following hour.
    base = model.default_inputs
    warm = model.run(model.start(), base, steps=6)
    warm.check()
    start = model.new_period(warm.end)
    analysis = model.with_settings(enable_reverse=True)
    west = model.slope_cells[:, 1] <= 2
    target = jnp.full(12, 0.1)  # Illustrative five-minute mean flows in m³/s.

    def inputs_for(factors):
        scale = jnp.where(west, factors[0], factors[1])
        return base.replace(slope_n=base.slope_n * scale)

    def flow_loss(factors):
        window = analysis.run(start, inputs_for(factors), steps=12)
        error = (window.discharge[:, 0] - target) / 0.1
        return jnp.mean(error**2), window.end

    factors = jnp.array([1.1, 0.9])
    evaluate = jax.jit(jax.value_and_grad(flow_loss, has_aux=True))
    (value, end), gradient = evaluate(factors)
    end.check(value, gradient)
    print(f"流量の損失 {float(value):.6g}")
    print(f"斜面粗度倍率による微分  左側 {float(gradient[0]):.6g}  右側 {float(gradient[1]):.6g}")

    # Carry the same roughness into the forecast.
    forecast = model.run(end, inputs_for(factors), steps=6)
    forecast.check()
    minutes = int(forecast.time_seconds[0]) // 60
    print(f"継続後の最初の水深（開始{minutes}分後） {float(forecast.gauge_depth[0, 0]):.6g} m")


def initial_depth_forecast(model):
    # The first four observations enter the loss. Predict the fifth from their end state.
    inputs = model.default_inputs

    def depth_loss(factor):
        state = model.start(river_depth=model.initial_river_depth * factor)
        window = model.run(state, inputs, steps=4)
        return jnp.mean((window.gauge_depth[:, 0] / 0.1 - 1) ** 2), window.end

    value, derivative, end = jax.jvp(depth_loss, (1.0,), (1.0,), has_aux=True)
    end.check(value, derivative)
    forecast = model.run(end, inputs, steps=1)
    forecast.check()
    print(f"水深の損失 {float(value):.6g}  初期河道水深倍率による微分 {float(derivative):.6g}")
    print(f"開始25分後の水深 {float(forecast.gauge_depth[0, 0]):.6g} m")


if __name__ == "__main__":
    main()
