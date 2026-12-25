"""Reproduce the two-step river depth carry and minimum-step diagnostics locally."""

import shutil
import subprocess
from pathlib import Path

from ...casefiles import Control, load_grid
from ..reference.build import COMPILER_FLAGS


TRIALS = {
    "blocked": (0.03, 5.0),
    "exchange": (0.03, 0.06),
    "minimum": (0.0006, 5.0),
}
def instrument(path, record):
    """Add stream writes to the verified RRI 1.4.2.7 main program."""
    declaration = "integer outer_end\n"
    startup = """open(newunit=outer_end, file='outer-end.bin', access='stream', form='unformatted', status='replace')
"""
    ending = """ if(t .eq. 2) then
  write(outer_end) time, sout, hr_idx, hs_idx, gampt_ff_idx, qr_ave_idx
  close(outer_end)
  stop
 endif
"""
    additions = {}
    if record:
        declaration += "integer outer_state, outer_rk, outer_k\n"
        startup += """open(newunit=outer_state, file='outer-state.bin', access='stream', form='unformatted', status='replace')
open(newunit=outer_rk, file='outer-rk.bin', access='stream', form='unformatted', status='replace')
write(outer_state) riv_count, slo_count, area, eps, ddt_min_riv
write(outer_state) riv_idx2i, riv_idx2j, slo_idx2i, slo_idx2j, area_ratio_idx
"""
        additions = {
            621: " write(outer_state) t, hr_idx, (hs(slo_idx2i(outer_k), slo_idx2j(outer_k)), outer_k=1,slo_count)\n",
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
        }
        ending = """ write(outer_state) hr_idx, hs_idx, sout
 if(t .eq. 2) then
  close(outer_state)
  close(outer_rk)
 endif
""" + ending
    additions.update({67: declaration, 598: startup, 991: ending})
    lines = path.read_bytes().splitlines(keepends=True)
    for line, code in sorted(additions.items(), reverse=True):
        lines.insert(line - 1, code.encode("ascii"))
    return b"".join(lines)


def prepare(root: Path, source: Path) -> None:
    import numpy as np

    template = source.parents[1] / "cases" / "rectangle" / "input"
    for record, variant in ((True, "record"), (False, "quiet")):
        (root / f"outer-{variant}.f90").write_bytes(instrument(source / "RRI.f90", record))
    for name, (roughness, levee) in TRIALS.items():
        work = root / name
        shutil.copytree(template, work)
        (work / "out").mkdir()
        control = Control(work)
        for line, value in {
            10: 1, 11: 1, 12: 1, 13: 4, 18: roughness, 38: 10, 39: 3.14, 40: 0,
            41: 1.0, 42: 0, 43: levee, 44: 0, 53: "initial-river.txt",
        }.items():
            control.set(line, value)
        control.set(51, 0, 1, 0, 0)
        control.save()
        control.file(3).write_text("0 1 1\n0\n3600 1 1\n0\n")
        _, acc = load_grid(control.file(5))
        _, direction = load_grid(control.file(6))
        river = acc > control.scalar(38)
        depth = np.where(river & (direction > 0), 1.15, 0.0)
        if name == "minimum":
            depth[1, 1] = 15.0
        np.savetxt(control.file(53), depth, fmt="%.17g")
        shutil.copytree(work, root / f"{name}-quiet")


def run_ifx(root: Path, compiled: Path) -> None:
    objects = sorted(path for path in compiled.glob("*.o") if path.name.lower() != "rri.o")
    if not objects:
        raise ValueError(f"Original RRI objects missing from {compiled}")
    for variant in ("record", "quiet"):
        executable = root / f"outer-{variant}"
        with (root / f"outer-{variant}-build.log").open("w") as log:
            subprocess.run(
                ["ifx", *COMPILER_FLAGS["ifx"].split(), "-I", str(compiled), "-o", str(executable),
                 str(root / f"outer-{variant}.f90"), *(str(path) for path in objects)],
                cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True,
            )
        for name in TRIALS:
            work = root / (name if variant == "record" else f"{name}-quiet")
            with (work / "ifx.log").open("w") as log:
                subprocess.run([str(executable)], cwd=work, stdout=log, stderr=subprocess.STDOUT, check=True)


def compare(root: Path) -> dict:
    from .outer_comparison import compare_depth, check_g
    from .hydraulic import Gates

    results = {}
    for name, shared in (("T05", False), ("T05-shared", True)):
        results[name] = compare_depth(root, shared)
    gates = Gates(root)
    check_g(root, gates)
    results["G-minimum"] = gates.finish()
    failures = [f"{name}: {failure}" for name, result in results.items() for failure in result["failures"]]
    return {"failures": failures, "results": results}
