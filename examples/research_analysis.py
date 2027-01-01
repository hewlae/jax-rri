"""Evaluate a river-depth correction against a downstream discharge target."""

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
        model = prepare(control, gauges={"middle": (2, 2), "downstream": (2, 3)}, limit=32)

    inputs = model.default_inputs
    warm = model.run(model.start(), inputs, steps=6)
    warm.check()
    # Start a new balance at 30 minutes. The observation at 45 minutes precedes the update.
    before = model.run(model.new_period(warm.end), inputs, steps=3)
    before.check()
    middle = model.river_cells[:, 1] == 2
    area = jnp.where(model.river_outlet, 0.0, model.river_storage_area)
    target = jnp.array([0.10, 0.09, 0.08])  # Synthetic downstream flow, m³/s.

    def analysis_loss(factor):
        depth = before.end.river_depth
        revised = jnp.where(middle, factor * depth, depth)
        adjusted, added = model.adjust_river_depth(before.end, river_depth=revised)
        after = model.run(adjusted, inputs, steps=3)
        error = (after.discharge[:, 1] - target) / 0.1
        return jnp.mean(error**2), (after, added)

    loss, derivative, (result, added) = jax.jvp(
        analysis_loss, (1.05,), (1.0,), has_aux=True,
    )
    mean = jnp.sum(area * result.end.river_depth) / jnp.sum(area)
    result.check(loss, derivative, added, mean)
    print(f"45分時点の補正水量 {float(added):+.6f} m³")
    print(f"流量の損失 {float(loss):.6g}  水深補正倍率による微分 {float(derivative):.6g}")
    print(f"60分時点の平均河道水深 {float(mean):.6f} m")
    print(f"55〜60分の下流の平均流量 {float(result.discharge[-1, 1]):.6f} m³/s")


if __name__ == "__main__":
    main()
