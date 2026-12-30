"""Start at a warm state, change roughness by region, and account for a depth update."""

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

    # The first six steps are common to all trials. Each step lasts five minutes.
    warm = model.run(model.start(), 6)
    warm.check()
    west = model.slope_cells[:, 1] <= 2
    area = jnp.where(model.river_outlet, 0.0, model.river_storage_area)

    def terminal_depth(factor):
        start = model.start_from(warm.end, slope_factor=jnp.where(west, factor, 1.0))
        before = model.run(start, 9)
        # Apply a 5% increase after the 45-minute observation, only in column 2.
        depth = before.end.river_depth
        revised = jnp.where(model.river_cells[:, 1] == 2, 1.05 * depth, depth)
        adjusted, added = model.adjust_river_depth(before.end, river_depth=revised)
        after = model.run(adjusted, 12)
        mean = jnp.sum(area * after.end.river_depth) / jnp.sum(area)
        return mean, (after, added)

    mean, derivative, (result, added) = jax.jvp(
        terminal_depth, (1.0,), (1.0,), has_aux=True,
    )
    result.check(mean, derivative, added)
    print(f"45分時点の補正水量 {float(added):+.6f} m³")
    print(f"60分時点の平均河道水深 {float(mean):.6f} m")
    print(f"左側2列の斜面粗度倍率による微分 {float(derivative):.6g} m")
    print(f"55〜60分の下流の平均流量 {float(result.discharge[-1, 1]):.6f} m³/s")


if __name__ == "__main__":
    main()
