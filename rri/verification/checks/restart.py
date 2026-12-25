"""Check checkpoint round trips and exact resumed outputs."""

from dataclasses import replace

import jax.numpy as jnp
import numpy as np

from ...checkpoint import FORMAT_VERSION, load_checkpoint
from ...solver import Settings, initial_state, snapshot_step, trajectory
from ..simulation.recording import simulate_case


def verify_restart(case, root):
    split, end = 6, 12
    case = replace(case, steps=end, snapshots=np.array([split, end]),
                   params=case.params._replace(ksv=np.full_like(case.params.ksv, 2.5e-7)))
    settings = Settings(case.dt, case.river_dt)
    signature = "restart-verification"
    continuous, resumed = root / "continuous", root / "resumed"
    continuous.mkdir()
    resumed.mkdir()
    baseline = simulate_case(case, settings, continuous, signature)
    checkpoint = continuous / f"checkpoint-{split:06d}.npz"

    args = (case.graph, case.params, case.forcing, case.gauge_river, settings)
    first, _ = trajectory(initial_state(case.graph, case.initial), np.arange(split - 1, dtype=np.int32), *args)
    first, _, _ = snapshot_step(first, jnp.int32(split - 1), *args)
    step, restored, _ = load_checkpoint(checkpoint, first, signature)
    bits_match = all(np.asarray(a).tobytes() == b.tobytes() for a, b in zip(first, restored, strict=True))
    repeated = simulate_case(case, settings, resumed, signature, resume=checkpoint)

    files = ("series.npz", "snapshot-000001.npz", "snapshot-000002.npz", f"checkpoint-{end:06d}.npz")
    exact = {name: (continuous / name).read_bytes() == (resumed / name).read_bytes() for name in files}
    wet_slope = int(np.count_nonzero(restored.hs))
    wet_river = int(np.count_nonzero(restored.hr))
    with np.load(checkpoint, allow_pickle=False) as stored:
        depth_format = stored["version"].item() == FORMAT_VERSION and "state_hr" in stored and "state_vr" not in stored
    wet_soil = int(np.count_nonzero(restored.infiltrated))
    return {
        "split_step": step, "total_steps": end, "state_field_count": len(first), "state_roundtrip_bitwise": bits_match,
        "checkpoint_format_version": FORMAT_VERSION, "river_depth_checkpoint": depth_format,
        "nonzero_slope_cells": wet_slope, "nonzero_river_cells": wet_river, "nonzero_infiltration_cells": wet_soil,
        "output_files_byte_equal": exact, "assessment_equal": baseline == repeated,
        "passed": bool(step == split and depth_format and bits_match and all(exact.values()) and baseline == repeated
                       and wet_slope and wet_river and wet_soil),
    }
