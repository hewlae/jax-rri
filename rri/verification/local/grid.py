"""Regenerate the G02 and R03 rectangle diagnostics."""

import json
from pathlib import Path
import shutil
import subprocess

from rri.casefiles import inventory, sha256_file, write_json

from . import grid_geometry, grid_outlets
from .coupling_support import instrument


_MAIN_SHA256 = "c1471801a5ae88580617228bd121c27650971548b0774ce4984a77f48879cb6c"

_END = """ if(t .eq. 1) then
  write(outer_end) time, sout, hr_idx, hs_idx, gampt_ff_idx, qr_ave_idx
  close(outer_end)
  stop
 endif
"""
_QUIET = {
    67: "integer outer_end\n",
    598: "open(newunit=outer_end,file='outer-end.bin',access='stream',form='unformatted',status='new')\n",
    991: _END,
}
_RECORDED = {
    **_QUIET,
    67: _QUIET[67] + "integer outer_state, outer_rk, outer_k, outlet_map\n",
    598: _QUIET[598] + """open(newunit=outer_state,file='outer-state.bin',access='stream',form='unformatted',status='new')
open(newunit=outer_rk,file='outer-rk.bin',access='stream',form='unformatted',status='new')
open(newunit=outlet_map,file='outlet-mapping.bin',access='stream',form='unformatted',status='new')
write(outer_state) riv_count, slo_count, area, eps, ddt_min_riv
write(outer_state) riv_idx2i, riv_idx2j, slo_idx2i, slo_idx2j, area_ratio_idx
write(outlet_map) riv_count, domain_riv_idx, down_riv_idx
write(outlet_map) (domain(riv_idx2i(k),riv_idx2j(k)), k=1,riv_count)
close(outlet_map)
""",
    620: " write(outer_state) t, hr_idx, (hs(slo_idx2i(outer_k), slo_idx2j(outer_k)), outer_k=1,slo_count)\n",
    625: " write(outer_state) vr_idx\n",
    645: "  write(outer_rk) t, time, ddt\n",
    **dict.fromkeys((650, 656, 662, 668, 674, 680), "  write(outer_rk) qr_idx, vr_temp\n"),
    691: "  write(outer_rk) errmax, vr_temp\n",
    700: "   write(outer_rk) 1, ddt, time, qr_ave_temp_idx\n",
    712: "   write(outer_rk) 0, ddt, time, qr_ave_temp_idx\n",
    721: " write(outer_state) vr_idx, hr_idx, qr_ave_idx\n",
    961: " write(outer_state) hs_idx\n",
    964: """ write(outer_state) hr_idx, hs_idx
 write(outer_state) (qrs(riv_idx2i(outer_k), riv_idx2j(outer_k)), outer_k=1,riv_count)
""",
    967: " write(outer_state) hs_idx\n",
    991: """ write(outer_state) hr_idx, hs_idx, sout
 close(outer_state)
 close(outer_rk)
""" + _END,
}


def prepare(root: Path, source: Path) -> None:
    main = source / "RRI.f90"
    if sha256_file(main) != _MAIN_SHA256:
        raise ValueError("Unexpected RRI.f90 SHA-256")
    template = source.parents[1] / "cases" / "rectangle" / "input"
    instrument(main, root / "geometry.f90", {67: "integer grid_dump\n", 625: grid_geometry.OBSERVE})
    instrument(main, root / "outlet-recorded.f90", _RECORDED)
    instrument(main, root / "outlet-quiet.f90", _QUIET)
    inputs = {}
    for name, options in grid_geometry.TRIALS.items():
        inputs[name] = grid_geometry.fixture(template, root / name, *options)
    for name, options in grid_outlets.TRIALS.items():
        inputs[name] = grid_outlets.fixture(template, root / name, *options)
        quiet = root / (name + "-quiet")
        shutil.copytree(root / name, quiet)
        inputs[quiet.name] = inventory(quiet)
    write_json(root / "fixture-inputs.json", inputs)


def run_ifx(root: Path, compiled: Path) -> None:
    root, compiled = root.resolve(), compiled.resolve()
    objects = sorted(path for path in compiled.glob("*.o") if path.name != "RRI.o")
    flags = ["ifx", "-O3", "-qopenmp"]
    with (root / "grid-ifx.log").open("wb") as log:
        for stem, trials in (
            ("geometry", grid_geometry.TRIALS),
            ("outlet-recorded", grid_outlets.TRIALS),
            ("outlet-quiet", (name + "-quiet" for name in grid_outlets.TRIALS)),
        ):
            executable = root / stem
            subprocess.run([*flags, "-I", compiled, "-c", f"{stem}.f90", "-o", f"{stem}.o"],
                           cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
            subprocess.run([*flags, "-o", executable, f"{stem}.o", *objects],
                           cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
            for name in trials:
                work = root / name
                with (work / "ifx.log").open("wb") as output:
                    subprocess.run([executable], cwd=work, stdout=output, stderr=subprocess.STDOUT, check=True)


def compare(root: Path) -> dict:
    import numpy as np

    inputs = json.loads((root / "fixture-inputs.json").read_text())
    expected = {*grid_geometry.TRIALS, *grid_outlets.TRIALS, *(name + "-quiet" for name in grid_outlets.TRIALS)}
    if inputs.keys() != expected:
        raise ValueError("Unexpected rectangle fixture inventory")
    for name, files in inputs.items():
        if not files or any(sha256_file(root / name / path) != digest for path, digest in files.items()):
            raise ValueError(f"Rectangle fixture input changed: {name}")

    results = {}
    failures = []
    observe = grid_outlets.record_jax()
    for scope, trials in (("G02", grid_geometry.TRIALS), ("R03", grid_outlets.TRIALS)):
        fixtures = {}
        for name in trials:
            work = root / name
            if scope == "G02":
                row, arrays = grid_geometry.compare_trial(work, inputs[name])
            else:
                row, arrays = grid_outlets.compare_trial(work, inputs[name], observe, name.split("-")[1])
            row["checks"] = {key: bool(value) for key, value in row["checks"].items()}
            np.savez_compressed(work / "comparison-arrays.npz", **arrays)
            fixtures[name] = row
        failed = [f"{name}: {check}" for name, row in fixtures.items() for check, passed in row["checks"].items() if not passed]
        results[scope] = {"fixtures": fixtures, "failures": failed, "passed": not failed}
        failures.extend(f"{scope}/{failure}" for failure in failed)
    return {**results, "failures": failures}
