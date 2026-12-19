"""R02 three-cell rectangular river boundary diagnostic."""

import ast
from hashlib import sha256
from inspect import getsource
from pathlib import Path
import struct
import subprocess


_RIVER_SOURCE_SHA256 = "5c3a0546e814bfc2f58bf51d65ab8c3f13d9754ecbd12310a8e34d091c49a9d6"
_TOLERANCE = 1e-12
_INPUT_RECORD = struct.Struct("<3i6d")
_OUTPUT_RECORD = struct.Struct("<12d3i")

_DRIVER = """module river_observations
  implicit none
  real(8) signed_gradient(3), effective_depth(3)
  integer donor(3)
end module

program boundary_probe
  use globals
  use dam_mod, only: damflg, dam_switch
  use river_observations
  implicit none
  integer in_unit, out_unit, trial, trials
  real(8) volume(3), flow(3), rate(3)

  riv_count = 3
  area = 4.d0
  ns_river = 0.03d0
  bound_riv_wlev_switch = 0
  bound_riv_disc_switch = 0
  div_switch = 0
  dam_switch = 0
  allocate(sec_map_idx(3),area_ratio_idx(3),damflg(3),down_riv_idx(3),domain_riv_idx(3))
  allocate(dis_riv_idx(3),width_idx(3),zb_riv_idx(3),dif_riv_idx(3))
  sec_map_idx = 0
  area_ratio_idx = 0.25d0
  damflg = 0
  down_riv_idx = [2,3,3]
  domain_riv_idx = [1,1,2]
  dis_riv_idx = 100.d0
  width_idx = [0.5d0, 0.25d0, 0.5d0]
  open(newunit=in_unit,file='boundary-input.bin',access='stream',form='unformatted',status='old')
  open(newunit=out_unit,file='boundary-output.bin',access='stream',form='unformatted',status='new')
  read(in_unit) trials
  do trial=1,trials
    read(in_unit) dif_riv_idx, zb_riv_idx, volume
    signed_gradient = 0.d0
    effective_depth = 0.d0
    donor = 0
    call funcr(volume,rate,flow)
    write(out_unit) flow, rate, signed_gradient, effective_depth, donor
  enddo
end program
"""


def _cases():
    delta = 2.0 ** -30
    rows = []
    for name, offset in (("below", -delta), ("equal", 0), ("above", delta)):
        rows.extend((
            (f"donor-{name}", (1, 1, 1), (0, 0, 0), (0.125 + offset, 0.125, 0)),
            (f"forward-wet-{name}", (1, 1, 1), (0, 0.25, 0), (0.25 + offset, 0, 0)),
            (f"reverse-wet-{name}", (1, 1, 1), (0.25, 0, 0), (0, 0.25 + offset, 0)),
            (f"kinematic-floor-{name}", (0, 1, 1), (0.1 + offset, 0, 0), (0.125, 0, 0)),
        ))
    rows.extend((
        ("dry", (1, 1, 1), (0, 0, 0), (0, 0, 0)),
        ("outlet-dry", (1, 1, 1), (0, 0.25, 0), (0.1, 0.125, 0)),
        ("outlet-wet", (1, 1, 1), (0, 0.25, 0), (0.1, 0.125, 0.5)),
        ("outlet-adverse-dry", (1, 0, 1), (0, 0, 0.25), (0, 0.125, 0)),
        ("outlet-surface-equal", (1, 0, 1), (0, 0, 0.25), (0, 0.25, 0.125)),
        ("outlet-level-cancellation", (1, 1, 1), (1000, 1000, 1000.1), (0, 0.1, 0)),
        ("interior-level-cancellation", (1, 1, 1), (1000, 1000.3, 1000), (0.3, 0, 0)),
    ))
    return rows


def _input_bytes():
    cases = _cases()
    return struct.pack("<i", len(cases)) + b"".join(
        _INPUT_RECORD.pack(*diffusion, *bed, *volume) for _, diffusion, bed, volume in cases
    )


def prepare(root: Path, source: Path) -> None:
    original = (source / "RRI_Riv.f90").read_bytes()
    if sha256(original).hexdigest() != _RIVER_SOURCE_SHA256:
        raise ValueError("Unexpected RRI_Riv.f90 SHA-256")
    lines = original.splitlines(keepends=True)
    # Each key is the original 1-based line before which to insert observations.
    insertions = {
        126: b"use river_observations",
        187: b" signed_gradient(k) = dh",
        188: b"  donor(k) = 1",
        191: b"  effective_depth(k) = hw",
        195: b"  donor(k) = -1",
        199: b"  effective_depth(k) = hw",
    }
    for line, addition in sorted(insertions.items(), reverse=True):
        lines.insert(line - 1, addition + b"\r\n")
    (root / "record-river.f90").write_bytes(b"".join(lines))
    (root / "driver.f90").write_text(_DRIVER, encoding="ascii")
    (root / "boundary-input.bin").write_bytes(_input_bytes())


def run_ifx(root: Path, compiled: Path) -> None:
    root, compiled = root.resolve(), compiled.resolve()
    objects = sorted(path for path in compiled.glob("*.o") if path.name not in {"RRI.o", "RRI_Riv.o"})
    flags = ["ifx", "-O3", "-qopenmp"]
    with (root / "river-build.log").open("wb") as log:
        def run(command):
            subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)

        run([*flags, "-I", compiled, "-c", "driver.f90", "-o", "driver.o"])
        run([*flags, "-o", "river-quiet", "driver.o", *objects, compiled / "RRI_Riv.o"])
        run([root / "river-quiet"])
        (root / "boundary-output.bin").rename(root / "boundary-quiet.bin")
        run([*flags, "-I", compiled, "-c", "record-river.f90", "-o", "record-river.o"])
        run([*flags, "-o", "river-record", "driver.o", *objects, "record-river.o"])
        run([root / "river-record"])


def _observing_rates():
    import jax
    from rri import solver

    tree = ast.parse(getsource(solver.river_rates))
    returns = [node for node in ast.walk(tree) if isinstance(node, ast.Return)]
    if len(returns) != 1 or not isinstance(returns[0].value, ast.Tuple) or len(returns[0].value.elts) != 2:
        raise ValueError("Unexpected return signature for river_rates")
    returns[0].value.elts.extend(ast.Name(id=name, ctx=ast.Load()) for name in ("gradient", "water", "forwards"))
    namespace = dict(vars(solver))
    exec(compile(ast.fix_missing_locations(tree), "<river observations>", "exec"), namespace)
    return jax.jit(namespace["river_rates"])


def _jax_rows(cases):
    import jax
    import numpy as np
    from rri import solver
    from rri.domain import Edges, Graph, Parameters

    observe = _observing_rates()
    unobserved = jax.jit(solver.river_rates)
    pair = np.array([0, 1], dtype=np.int32)
    empty = Edges(pair[:0], pair[:0], np.empty(0), np.empty(0), np.empty(0, dtype=bool))
    outlet = np.array([False, False, True])
    params = Parameters(np.full(3, 0.4), np.full(3, 0.03), *(np.zeros(3) for _ in range(7)))
    for _, diffusion, bed, volume in cases:
        graph = Graph(
            np.array(bed, dtype=np.float64), outlet, empty, np.arange(3), outlet,
            Edges(pair, pair + 1, np.full(2, 100.0), np.array([0.5, 0.25]), np.asarray(diffusion[:2]) == 0),
            np.zeros(3), np.zeros(3), np.array([2.0, 4.0, 2.0]), np.ones(3), 4.0,
        )
        state = np.array(volume, dtype=np.float64)
        rate, flow, gradient, depth, forwards = observe(state, params, graph)
        quiet = unobserved(state, params, graph)
        same = all(np.asarray(a).tobytes() == np.asarray(b).tobytes() for a, b in zip((rate, flow), quiet, strict=True))
        yield (np.asarray(flow), np.asarray(rate), np.asarray(gradient), np.asarray(depth), np.where(forwards, 1, -1), same)


def _read_output(path, count):
    import math

    raw = path.read_bytes()
    if len(raw) != count * _OUTPUT_RECORD.size:
        raise ValueError(f"Unexpected river output size: {path}")
    for row in _OUTPUT_RECORD.iter_unpack(raw):
        if not all(math.isfinite(value) for value in row[:12]):
            raise ValueError(f"Nonfinite river output: {path}")
    return raw


def compare(root: Path) -> dict:
    import numpy as np

    cases = _cases()
    if (root / "boundary-input.bin").read_bytes() != _input_bytes():
        raise ValueError("Unexpected river boundary input")
    recorded = _read_output(root / "boundary-output.bin", len(cases))
    quiet = _read_output(root / "boundary-quiet.bin", len(cases))
    report = {}
    failures = []
    for index, (case, ref, jax_row) in enumerate(zip(cases, _OUTPUT_RECORD.iter_unpack(recorded), _jax_rows(cases), strict=True)):
        name, diffusion, bed, volume = case
        flow, rate, gradient, depth, donor, observer_equal = jax_row
        offset = index * _OUTPUT_RECORD.size
        end = offset + 6 * 8
        same = recorded[offset:end] == quiet[offset:end]
        observed_errors = {}
        for key, actual, expected in (
            ("flow_m3s", flow, ref[:3]),
            ("net_rate_m3s", rate, ref[3:6]),
            ("gradient", gradient, ref[6:8]),
            ("wet_depth_m", depth, ref[9:11]),
        ):
            if not np.isfinite(actual).all():
                raise ValueError(f"Nonfinite JAX river output: {name}/{key}")
            observed_errors[key] = {"max_abs": float(np.max(np.abs(actual - expected)))}
        wet = depth > 0
        ref_wet = np.asarray(ref[9:11]) > 0
        checks = {
            "donor": donor.tolist() == list(ref[12:14]),
            "wet_donor": wet.tolist() == ref_wet.tolist(),
            "jax_observer_bitwise_equal": observer_equal,
            "fortran_observer_bitwise_equal": same,
            "flow": observed_errors["flow_m3s"]["max_abs"] <= _TOLERANCE,
            "net_rate": observed_errors["net_rate_m3s"]["max_abs"] <= _TOLERANCE,
        }
        report[name] = {
            "bed_m": bed, "volume_m3": volume, "diffusion": diffusion,
            "donor_fortran": list(ref[12:14]), "donor_jax": donor.tolist(),
            "wet_fortran": ref_wet.tolist(), "wet_jax": wet.tolist(),
            **observed_errors, "checks": checks,
        }
        failures.extend(f"{name}: {check}" for check, passed in checks.items() if not passed)
    return {
        "cases": report, "absolute_tolerance_m3s": _TOLERANCE,
        "fortran_observer_bitwise_equal": all(row["checks"]["fortran_observer_bitwise_equal"] for row in report.values()),
        "failures": failures,
    }
