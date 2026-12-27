"""Two differentiable objectives on the same synthetic catchment."""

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
        model = prepare(control, gauges=["downstream"], limit=16)

    # Fixed targets illustrate how to define a loss. Both series have shape (steps, 1).
    def flow_loss(factor):
        start = model.start(slope_factor=factor)
        series = model.run(start, model.steps, adjoint=True)
        return jnp.mean((series.discharge / 0.1 - 1) ** 2), series

    evaluate = jax.jit(jax.value_and_grad(flow_loss, has_aux=True))
    (value, series), gradient = evaluate(1.0)
    series.check(value, gradient)
    print(f"流量の損失 {float(value):.6g}  斜面粗度倍率による微分 {float(gradient):.6g}")

    # Only the first four observations enter the depth loss.
    def depth_loss(factor):
        start = model.start(river_depth=model.river_depth * factor)
        window = model.run(start, 4)
        return jnp.mean((window.stage / 0.1 - 1) ** 2), window

    value, derivative, window = jax.jvp(depth_loss, (1.0,), (1.0,), has_aux=True)
    window.check(value, derivative)
    print(f"水深の損失 {float(value):.6g}  初期河道水深倍率による微分 {float(derivative):.6g}")

    forecast = model.run(window.end, model.steps)
    forecast.check()
    minutes = int(forecast.time_seconds[0]) // 60
    print(f"継続後の最初の水深（開始{minutes}分後） {float(forecast.stage[0, 0]):.6g} m")


if __name__ == "__main__":
    main()
