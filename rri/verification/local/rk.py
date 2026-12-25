"""T03: test a prescribed error ratio and the six Cash–Karp clamps independently."""

import itertools
import subprocess

import numpy as np


DRIVER = """program rk_boundary
 use runge_mod, only: ddt_min_riv, safety, pshrnk, b21,b31,b32,b41,b42,b43,b51,b52,b53,b54, &
   b61,b62,b63,b64,b65,c1,c3,c4,c6,dc1,dc3,dc4,dc5,dc6
 implicit none
 integer inp, out, trial, rejected, endpoint
 real(8) errmax, ddt, start_ddt, elapsed
 real(8) vr_idx(3), fr(3), qr_idx(3), vr_temp(3), qr_ave_temp_idx(3), vr_err(3), supplied_rate(3)
 real(8) kr2(3), kr3(3), kr4(3), kr5(3), kr6(3)
 open(newunit=inp,file='inputs.bin',access='stream',form='unformatted',status='old')
 open(newunit=out,file='fortran-control.bin',access='stream',form='unformatted',status='new')
 do trial=1,9
  read(inp) errmax, ddt
  start_ddt=ddt
  rejected=0
  endpoint=0
  elapsed=0.d0
{reject_line}
   rejected=1
{shrink}
  else
{floor_line}
    endpoint=1
   endif
   elapsed=ddt
  endif
  write(out) errmax,start_ddt,rejected,endpoint,ddt,elapsed
 enddo
 close(out)
 read(inp) vr_idx, supplied_rate, ddt
 close(inp)
 open(newunit=out,file='fortran-stages.bin',access='stream',form='unformatted',status='new')
 qr_ave_temp_idx=0.d0
{stages}
{error}
 write(out) vr_err
 close(out)
contains
 subroutine funcr(volume,rate,flow)
  real(8), intent(in) :: volume(3)
  real(8), intent(out) :: rate(3), flow(3)
  rate=supplied_rate
  flow=volume
 end subroutine
end program
"""


def triplet(center):
    return np.array([np.nextafter(center, 0.0), center, np.nextafter(center, np.inf)], dtype="<f8")


def prepare(root, source):
    # Extract the numerical statements from the user's verified CUI distribution.
    lines = (source / "RRI.f90").read_text(encoding="latin-1").splitlines()
    record = "  write(out) vr_temp"
    stages = []
    for n in range(646, 684):
        line = lines[n - 1]
        if n in (650, 656, 662, 668, 674, 680):
            stages.extend((record, line, record))
        else:
            stages.append(line)
    (root / "driver.f90").write_text(DRIVER.format(
        reject_line=lines[691], shrink="\n".join(lines[693:695]), floor_line=lines[703],
        stages="\n".join(stages), error=lines[683],
    ), encoding="latin-1")
    write_inputs(root)


def write_inputs(root):
    with (root / "inputs.bin").open("xb") as stream:
        np.array(list(itertools.product(triplet(1.0), triplet(0.1))), dtype="<f8").tofile(stream)
        np.r_[triplet(0.2), np.full(3, -1.0), 1.0].astype("<f8").tofile(stream)


def run_ifx(root, compiled):
    objects = sorted(p for p in compiled.glob("*.o") if p.name != "RRI.o")
    subprocess.run(["ifx", "-O3", "-qopenmp", "-I", compiled, "driver.f90", *objects,
                    "-o", "driver"], cwd=root, check=True)
    subprocess.run(["./driver"], cwd=root, check=True)


def compare(root):
    from .rk_observation import assess

    return assess(root)
