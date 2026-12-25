"""Rectangular surface–river exchange probes."""
from inspect import getsource

import numpy as np

from .coupling_support import differences, read, replace_once, instrument

DRIVER = """module exchange_trace
  integer :: flags(4)
end module

program probe
  use globals
  use exchange_trace
  implicit none
  real(8) hr(1,1), hs(1,1)
  integer inputs, outputs, i, n

  nx = 1
  ny = 1
  allocate(domain(1,1), riv(1,1), depth(1,1), height(1,1), qrs(1,1))
  allocate(riv_ij2idx(1,1), len_riv_idx(1), sec_map_idx(1), width_idx(1), area_ratio_idx(1))
  domain = 1
  riv = 1
  riv_ij2idx = 1
  sec_map_idx = 0
  open(newunit=inputs, file='exchange-input.bin', access='stream', form='unformatted', status='old')
  open(newunit=outputs, file='exchange-output.bin', access='stream', form='unformatted', status='replace')
  read(inputs) n
  do i=1,n
    read(inputs) dt, area, len_riv_idx, width_idx, depth, height, hs, hr
    area_ratio_idx = width_idx * len_riv_idx / area
    flags = 0
    call funcrs(hr, hs)
    write(outputs) flags, qrs * dble(dt), hr, hs
  enddo
end program
"""

def exchange_cases():
    """Construct exact shared h1/h2 thresholds using dyadic surface depths."""
    def fixture(dt, slope, top, crest):
        return (dt, 4.0, 2.0, 0.5, 1.0, crest, slope, 1.0 + top)

    delta = 2.0 ** -30
    rows = {"fall_no_levee": fixture(1, 0.03125, -0.125, 0.0)}
    for suffix, factor in (("below", -1), ("equal", 0), ("above", 1)):
        offset = factor * delta
        rows.update({
            f"bank_{suffix}": fixture(1, 0.03125, offset, 0.125),
            f"river_crest_{suffix}": fixture(1, 0.0625, 0.125 + offset, 0.125),
            f"slope_crest_{suffix}": fixture(1, 0.125 + offset, 0.0625, 0.125),
            f"river_two_thirds_{suffix}": fixture(1, 0.375 + offset, 0.5, 0.125),
            f"slope_two_thirds_{suffix}": fixture(1, 0.5, 0.375 + offset, 0.125),
        })
    rows.update({
        "fall_cap": fixture(100, 0.03125, -0.375, 0.0),
        "fall_redistribution": fixture(100, 0.125, -0.125, 0.0),
        "river_cap_redistribution": fixture(100, 0.25, 0.5, 0.125),
        "slope_cap_redistribution": fixture(100, 0.5, 0.25, 0.125),
        "river_submerged_redistribution": fixture(1, 0.3125, 0.375, 0.125),
        "slope_submerged_redistribution": fixture(1, 0.375, 0.3125, 0.125),
        "zero_head": fixture(1, 0.0, 0.0, 0.0),
    })
    return rows


def observed_exchange():
    import jax
    from rri import solver

    source = getsource(solver.crest_exchange)
    anchor = "    return (transfer, blocked) if with_blocked else transfer\n"
    source = replace_once(source, anchor, """    primary = jnp.where(fall, 1, jnp.where(blocked, 2, jnp.where(from_river, 3, 4)))
    law = jnp.where(fall | blocked, 0, jnp.where(free_overflow, 1, 2))
    cap = jnp.where(fall, (2 / 3) ** 1.5 * hs * square_root(GRAVITY * hs) * scale > hs,
                    (~blocked) & (jnp.where(law == 1, free, submerged) * scale > jnp.where(from_river, h1 * ratio, h1)))
    return transfer, primary, law, cap, ~blocked & cross
""")
    namespace = dict(vars(solver))
    exec(compile(source, "<exchange observation>", "exec"), namespace)
    return jax.jit(namespace["crest_exchange"])



def compare_exchange_raw(work, names, *, has_quiet, selected=None):
    import jax.numpy as jnp
    from rri import solver

    inputs_dtype = np.dtype([("dt", "<i4"), ("values", "<f8", 7)])
    with (work / "exchange-input.bin").open("rb") as stream:
        count, = read(stream, 1, "<i4")
        inputs = read(stream, count, inputs_dtype)
        if stream.read(1):
            raise ValueError("Unexpected exchange input data")
    output_dtype = np.dtype([("flags", "<i4", 4), ("state", "<f8", 3)])
    traced = read_exchange_output(work / "exchange-output.bin", len(names), output_dtype)
    observer_equal = None
    if has_quiet:
        quiet = read_exchange_output(work / "exchange-quiet.bin", len(names), output_dtype)
        observer_equal = quiet["state"].tobytes() == traced["state"].tobytes()
    probe = observed_exchange()
    report = {}
    for name, control, row in zip(names, inputs, traced, strict=True):
        if selected is not None and name not in selected:
            continue
        dt = int(control["dt"])
        area, length, width, bank, crest, hs, hr = map(float, control["values"])
        ratio = width * length / area
        inputs = (hs, hr, bank, crest, ratio, 2 * dt * length / area)
        transfer, *flags = probe(*inputs)
        ordinary = solver.crest_exchange(*map(jnp.float64, inputs))
        after = [float(transfer), hr + float(transfer) / ratio, hs - float(transfer)]
        report[name] = {
            "inputs": dict(zip(("dt", "cell_area", "length", "width", "bank", "crest", "slope", "river"), (dt, area, length, width, bank, crest, hs, hr))),
            "fortran_flags": row["flags"].tolist(), "jax_flags": [int(flag) for flag in flags],
            "transfer_m": differences([after[0]], row["state"][0:1]),
            "river_after_m": differences([after[1]], row["state"][1:2]),
            "slope_after_m": differences([after[2]], row["state"][2:3]),
            "jax_observer_effect_m": differences([float(ordinary)], [float(transfer)]),
        }
    return {"flags": ["primary", "overflow_law", "capped", "redistribution_iterations_or_flag"],
            "primary": ["fall", "blocked", "river_to_slope", "slope_to_river"], "laws": ["none", "free", "submerged"],
            "fortran_observer_bitwise_equal": observer_equal, "cases": report}


def check_exchange(root, scope):
    from rri.verification.checks.gradients import verify_zero_exchange_head

    # The first ten probes cover fall and the three triplets around the bank
    # or levee. The remaining probes cover the overflow laws and redistribution.
    branch_cases = {"fall_no_levee"}
    branch_cases.update(f"{boundary}_{side}" for boundary in ("bank", "river_crest", "slope_crest")
                        for side in ("below", "equal", "above"))
    selected = branch_cases if scope == "X01" else set(exchange_cases()) - branch_cases
    report = compare_exchange_raw(root / "exchange", exchange_cases(), has_quiet=True, selected=selected)
    blocks = [(report, 4)]
    if scope == "X02":
        states = [(name, values[-2], values[-1]) for name, values in zero_head_cases().items()]
        zero_root = root / "zero-head"
        zero = compare_exchange_raw(zero_root, [name for name, _, _ in states], has_quiet=False)
        for name, hs, hr in states:
            controls = zero["cases"][name]["inputs"]
            if (controls["slope"], controls["river"]) != (hs, hr):
                raise ValueError("Saved zero-head input labels differ from the binary controls")
        report["zero_head_fortran"] = zero
        report["zero_head_verify"] = verify_zero_exchange_head()
        blocks.append((zero, 2))
    # This is the existing absolute bound for the archived zero-head probes.
    tolerance = 1e-15
    failures = []
    for block, flag_count in blocks:
        for name, row in block["cases"].items():
            row["checks"] = {
                "branch_flags": row["jax_flags"][:flag_count] == row["fortran_flags"][:flag_count],
                "depths_and_transfer": all(row[key]["max_abs"] < tolerance for key in
                                           ("transfer_m", "river_after_m", "slope_after_m")),
                "jax_observer_equal": row["jax_observer_effect_m"]["different_values"] == 0,
            }
            failures.extend(f"{name}: {key}" for key, result in row["checks"].items() if not result)
    if not report["fortran_observer_bitwise_equal"]:
        failures.append("Fortran observer changed exchange results")
    if scope == "X02":
        verify = report["zero_head_verify"]
        if not verify["passed"]:
            failures.append("Production verify zero-head gradient or transfer sign")
        for (name, row), transfer in zip(zero["cases"].items(), verify["exchange_m"], strict=True):
            row["checks"]["observer_and_differentiated_transfer_equal"] = row["transfer_m"]["jax"] == transfer
            if not row["checks"]["observer_and_differentiated_transfer_equal"]:
                failures.append(f"{name}: observer differs from differentiated transfer")
    report.update(failures=failures, absolute_tolerance_m=tolerance)
    return report




def zero_head_cases():
    wet = 2.0 ** -25
    return {
        name: (1, 4.0, 2.0, 0.5, 1.0, 0.0, slope, 1.0 + river_top)
        for name, slope, river_top in (
            ("below_bank", 0.0, -wet), ("zero", 0.0, 0.0), ("above_bank", 0.0, wet),
            ("wet_slope", wet, 0.0), ("both_wet_equal", wet, wet),
        )
    }


def prepare_exchange(root, source):
    for name, cases in (("exchange", exchange_cases()), ("zero-head", zero_head_cases())):
        work = root / name
        work.mkdir()
        with (work / "exchange-input.bin").open("wb") as stream:
            np.array([len(cases)], dtype="<i4").tofile(stream)
            for dt, *values in cases.values():
                np.array([dt], dtype="<i4").tofile(stream)
                np.array(values, dtype="<f8").tofile(stream)
    work = root / "exchange"
    (work / "driver.f90").write_text(DRIVER)
    instrument(source / "RRI_RivSlo.f90", work / "observed.f90", EXCHANGE_OBSERVATIONS)


EXCHANGE_OBSERVATIONS = {
    6: "use exchange_trace\n",
    38: "flags(1) = 1\n",
    40: "if (hrs > hs(i,j)) flags(3) = 1\n",
    52: "flags(4) = flags(4) + 1\n",
    71: "flags(1) = 2\n",
    81: "flags(1) = 3\n",
    84: "flags(2) = 1\n",
    87: "flags(2) = 2\n",
    93: "if (abs(hrs/ar) > hr_top - height(i,j)) flags(3) = 1\n",
    108: "flags(4) = flags(4) + 1\n",
    130: "flags(1) = 4\n",
    133: "flags(2) = 1\n",
    136: "flags(2) = 2\n",
    140: "if (hrs > hs_top - height(i,j)) flags(3) = 1\n",
    153: "flags(4) = flags(4) + 1\n",
}


def read_exchange_output(path, count, dtype):
    with path.open("rb") as stream:
        result = read(stream, count, dtype)
        if stream.read(1):
            raise ValueError(f"Unexpected trailing data: {path}")
        return result
