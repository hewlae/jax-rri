"""A-hydraulic verification of a regenerated Solo 30s river window."""

import json
from pathlib import Path
import shutil
import subprocess

from rri.casefiles import Control, inventory, sha256_file, write_json

from .basin_reference import instrument_main


COMPLETED_STEPS = 2137
HOTSPOT = (48, 259)
TRIALS = {
    "fixed-1": (1, 1.0), "fixed-60": (1, 60.0),
    "adaptive": (0, 60.0), "adaptive-end-only": (0, 60.0),
}


def _generate_shared_state(case):
    import numpy as np
    from rri.execution import DIRECT_OUTPUT_BATCH_STEPS, check_state
    from rri.solver import Settings, initial_state, trajectory

    state = initial_state(case.graph, case.initial)
    settings = Settings(case.dt, case.river_dt)
    for first in range(0, COMPLETED_STEPS, DIRECT_OUTPUT_BATCH_STEPS):
        stop = min(first + DIRECT_OUTPUT_BATCH_STEPS, COMPLETED_STEPS)
        steps = np.arange(first, stop, dtype=np.int32)
        state, _ = trajectory(state, steps, case.graph, case.params, case.forcing, case.gauge_river, settings)
        check_state(state)
    return state


def _write_start(path, shape, slope, river, vr, hs, infiltration, fixed, dt):
    import numpy as np

    for value, size in ((vr, len(river)), (hs, len(slope)), (infiltration, len(slope))):
        if value.shape != (size,) or not np.isfinite(value).all() or np.any(value < 0):
            raise ValueError("Invalid shared basin state")
    if np.any(infiltration):
        raise ValueError("The basin diagnostic requires zero infiltration")

    river_rows = np.empty(len(river), dtype=[("i", "<i4"), ("j", "<i4"), ("v", "<f8")])
    river_rows["i"], river_rows["j"], river_rows["v"] = *river.T, vr
    slope_rows = np.empty(len(slope), dtype=[("i", "<i4"), ("j", "<i4"), ("hs", "<f8"), ("infiltration", "<f8")])
    slope_rows["i"], slope_rows["j"], slope_rows["hs"], slope_rows["infiltration"] = *slope.T, hs, infiltration

    with path.open("xb") as stream:
        np.asarray([shape[1], shape[0], len(river), len(slope), COMPLETED_STEPS, fixed], dtype="<i4").tofile(stream)
        np.asarray([dt], dtype="<f8").tofile(stream)
        river_rows.tofile(stream)
        slope_rows.tofile(stream)


def prepare_case(seed, source):
    import numpy as np
    from rri.domain import load_case

    official = source.parents[1] / "cases" / "solo30s" / "input"
    shutil.copytree(official, seed)
    control = Control(seed)
    for line in (38, 44):
        value = control.scalar(line)
        if int(value) != value:
            raise ValueError(f"Expected integer basin control at line {line}")
        control.set(line, int(value))
    control.save()
    case = load_case(seed)
    if case.dt != 600 or case.river_dt != TRIALS["adaptive"][1] or case.steps <= COMPLETED_STEPS:
        raise ValueError("Unexpected Solo 30s time controls")
    if np.any(case.params.ksv):
        raise ValueError("The basin diagnostic requires zero vertical conductivity")
    slope = np.column_stack(np.nonzero(case.slope_index >= 0)) + 1
    river = slope[case.graph.river_cell]
    if not np.any(np.all(river[case.graph.river.source] == HOTSPOT, axis=1)):
        raise ValueError("Expected a routed river cell at the Solo 30s hotspot")
    return case, official, slope, river


def prepare(root: Path, source: Path) -> None:
    import numpy as np
    from rri.solver import river_volume

    instrument_main(source / "RRI.f90", root / "basin-probe.f90")
    seed = root / "adaptive"
    case, official, slope, river = prepare_case(seed, source)
    state = _generate_shared_state(case)
    vr = np.asarray(river_volume(state.hr, case.graph))
    hs, infiltration = np.asarray(state.hs), np.asarray(state.infiltrated)
    frozen = root / "shared-state.npz"
    np.savez_compressed(frozen, step=COMPLETED_STEPS, state_vr=vr, state_hs=hs, state_infiltrated=infiltration)
    for name in TRIALS.keys() - {"adaptive"}:
        shutil.copytree(seed, root / name)
    inputs = {}
    for name, (fixed, dt) in TRIALS.items():
        work = root / name
        (work / "out").mkdir()
        _write_start(work / "river-start.bin", case.shape, slope, river, vr, hs, infiltration, fixed, dt)
        inputs[name] = inventory(work)
    write_json(root / "basin-inputs.json", {
        "case": "solo30s", "official_inputs": inventory(official),
        "completed_before_window": COMPLETED_STEPS,
        "interval_s": [COMPLETED_STEPS * case.dt, (COMPLETED_STEPS + 1) * case.dt],
        "hotspot_1based": list(HOTSPOT),
        "trials": TRIALS, "inputs": inputs, "shared_state_sha256": sha256_file(frozen),
    })


def compile_probe(root, compiled, flags):
    objects = sorted(path for path in compiled.glob("*.o") if path.name != "RRI.o")
    with (root / "basin-ifx.log").open("wb") as log:
        executable = root / "basin-probe"
        subprocess.run([*flags, "-I", compiled, "-c", "basin-probe.f90", "-o", "basin-probe.o"],
                       cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
        subprocess.run([*flags, "-o", executable, "basin-probe.o", *objects],
                       cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
    return executable


def run_observer(executable, work, observer):
    with (work / "ifx.log").open("wb") as output:
        subprocess.run([executable, observer], cwd=work, stdout=output, stderr=subprocess.STDOUT, check=True)
    if (work / "river-attempts.bin").is_file() != (observer == "record"):
        raise ValueError(f"Unexpected basin observer output: {work}")


def run_ifx(root: Path, compiled: Path) -> None:
    executable = compile_probe(root.resolve(), compiled.resolve(), ["ifx", "-O3", "-qopenmp"])
    for name in TRIALS:
        observer = "quiet" if name == "adaptive-end-only" else "record"
        run_observer(executable, root / name, observer)


def compare(root: Path) -> dict:
    from .basin_comparison import check_a
    from .hydraulic import Gates

    meta = json.loads((root / "basin-inputs.json").read_text())
    if sha256_file(root / "shared-state.npz") != meta["shared_state_sha256"]:
        raise ValueError("Shared basin state changed")
    if meta["inputs"].keys() != TRIALS.keys():
        raise ValueError("Unexpected basin trial inventory")
    for name, files in meta["inputs"].items():
        if not files or any(sha256_file(root / name / path) != digest for path, digest in files.items()):
            raise ValueError(f"Basin trial input changed: {name}")
    gates = Gates(root)
    check_a(root, meta, gates)
    return {"completed_before_window": COMPLETED_STEPS, "interval_s": meta["interval_s"], **gates.finish()}
