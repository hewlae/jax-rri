"""Run slope and Green–Ampt probes against a local CUI 1.4.2.7 source tree."""

import json
from pathlib import Path
import subprocess


DELTA = 2.0 ** -30
OFFSET = (("below", -DELTA), ("equal", 0.0), ("above", DELTA))
SCOPES = {"S01": "diffusion-", "S02": "kinematic-", "S03": ("lateral", "no-ka", "no-soil"),
          "S04": ("confluence",), "I01": "infiltration-"}
FLOW_ATOL_MPS = 1e-16

PROBE = """open(newunit=diag_in,file='surface-input.bin',access='stream',form='unformatted',status='old')
open(newunit=diag_out,file='surface-output.bin',access='stream',form='unformatted',status='replace')
read(diag_in) diag_n, diag_cases
if(slo_count /= diag_n .or. riv_count /= 0) error stop 'Unexpected grid for surface probe'
write(diag_out) slo_count, lmax, area
write(diag_out) slo_idx2i,slo_idx2j,down_slo_idx,down_slo_1d_idx,dif_slo_idx
qp_t_idx = 0.d0
do diag_trial=1,diag_cases
 read(diag_in) hs_idx,gampt_ff_idx
 do diag_cell=1,slo_count
  call h2lev(hs_idx(diag_cell),diag_cell,hs_temp(diag_cell))
 enddo
{route}
 write(diag_out) hs_idx,gampt_ff_idx,zb_slo_idx + hs_temp,fs,qs_idx
{infiltrate}
 write(diag_out) hs_idx,gampt_ff_idx,gampt_f_idx
enddo
close(diag_out)
stop
"""


def fixtures():
    from rri.domain import D8

    def cases(values):
        return {name: ((a, b), (0.0, 0.0)) for name, (a, b) in values.items()}

    diffusion = cases({
        "negative_head": (0.0, 0.25), "zero_head": (0.25, 0.25), "positive_head": (0.25, 0.0),
        "dry": (0.0, 0.0),
    })
    data = {}
    for eight in (0, 1):
        for direction in (1, 2, 4, 8):
            data[f"diffusion-{8 if eight else 4}-{direction}"] = (direction, (1.0, 1.0), {9: eight}, diffusion)
    data["diffusion-wetting"] = (1, (0.25, 0.5), {}, cases({
        suffix: (0.25 + offset, 0.0) for suffix, offset in OFFSET
    }))
    for direction in sorted(key for key in D8 if key > 0):
        data[f"kinematic-{direction}"] = (direction, (0.2, 0.0), {20: 0}, cases({"wet": (0.125, 0.0)}))
    for suffix, offset in OFFSET:
        data[f"kinematic-floor-{suffix}"] = (1, (0.1 + offset, 0.0), {20: 0}, cases({"wet": (0.125, 0.0)}))
    data["kinematic-adverse"] = (1, (0.0, 0.2), {20: 0}, cases({"wet": (0.125, 0.0)}))
    thresholds = {
        f"{threshold}-{suffix}": (center + offset, 0.0)
        for threshold, center in (("dm", 0.25), ("da", 0.5)) for suffix, offset in OFFSET
    }
    for name, ka, depth in (("lateral", 0.015625, 1.0), ("no-ka", 0.0, 1.0), ("no-soil", 0.015625, 0.0)):
        data[name] = (1, (2.0, 1.0), {22: depth, 28: ka}, cases(thresholds))
    data["infiltration-suction"] = (1, (1.0, 1.0), {22: 1, 25: 0.0009765625, 26: 0.125}, {
        f"uptake-floor-{suffix}": ((0.25, 0.25), (0.01 + offset, 0.01 + offset)) for suffix, offset in OFFSET
    })
    depth = {
        f"availability-{suffix}": ((0.015625 + offset, 0.015625 + offset), (0.125, 0.125))
        for suffix, offset in OFFSET
    }
    depth.update({
        f"storage-ceiling-{suffix}": ((0.25, 0.25), (0.5 + offset, 0.5 + offset))
        for suffix, offset in OFFSET
    })
    for name, ks, ds in (("infiltration-limits", 0.0009765625, 1), ("infiltration-off", 0.0, 1),
                         ("infiltration-no-soil", 0.0009765625, 0)):
        data[name] = (1, (1.0, 1.0), {22: ds, 25: ks}, depth)
    return data


def write_fixture(work, cells, changes, states):
    import numpy as np
    from rri.casefiles import inventory

    work.mkdir()
    records = {
        1: "RRI_Input_Format_Ver1_4_2", 3: "rain.txt", 4: "elevation.asc",
        5: "accumulation.asc", 6: "direction.asc", 8: 1, 9: 1, 10: 1, 11: 16,
        12: 1, 13: 4, 16: "600 600", 18: 0.03, 19: 1, 20: 1, 21: 0.25, 23: 0.5,
        29: 0.25, 30: 2, 38: -1, 39: 5, 41: 0.95, 51: "0 0 0 0",
        57: "0 0", 61: "0 0", 66: "land.asc", 78: "0 0",
        87: "0 0 0 0 0 0 0 0 0 0", 97: "out/storage.dat", **changes,
    }
    (work / "RRI_Input.txt").write_text(
        "".join(f"{records.get(line, 0)}\n" for line in range(1, 101))
    )
    (work / "rain.txt").write_text("0 1 1\n0\n3600 1 1\n0\n")
    dem = np.full((5, 5), -9999.0)
    direction_map = np.full((5, 5), -9999, dtype=int)
    land_map = np.ones((5, 5), dtype=int)
    for cell, height, code, land in cells:
        dem[cell] = height
        direction_map[cell] = code
        land_map[cell] = land
    layers = {"elevation.asc": dem, "accumulation.asc": np.where(dem == -9999, -9999, 0),
              "direction.asc": direction_map, "land.asc": land_map}
    for name, values in layers.items():
        with (work / name).open("w") as stream:
            stream.write("ncols 5\nnrows 5\nxllcorner 0\nyllcorner 0\ncellsize 100\nNODATA_value -9999\n")
            np.savetxt(stream, values, fmt="%.17g")
    order = sorted(range(len(cells)), key=lambda index: cells[index][0])
    with (work / "surface-input.bin").open("wb") as stream:
        np.asarray((len(cells), len(states)), dtype="<i4").tofile(stream)
        for fields in states.values():
            np.asarray(fields, dtype="<f8")[:, order].tofile(stream)
    setup = {"states": list(states), "inputs": inventory(work)}
    (work / "out").mkdir()
    return setup


def prepare(root: Path, source: Path) -> None:
    # Insert only measurements into the local, fingerprint-verified main program.
    program = (source / "RRI.f90").read_bytes().splitlines(keepends=True)
    for line, addition in (
        (598, PROBE.format(route=program[779].decode("latin-1").strip(),
                           infiltrate=program[965].decode("latin-1").strip())),
        (67, "integer diag_in,diag_out,diag_n,diag_cases,diag_trial,diag_cell\n"),
    ):
        program.insert(line - 1, addition.encode("ascii"))
    (root / "surface_driver.f90").write_bytes(b"".join(program))

    write_inputs(root)


def write_inputs(root):
    """Generate the same synthetic cases for live and archived comparisons."""
    from rri.casefiles import write_json
    from rri.domain import D8

    setup = {}
    for name, (direction, elevations, controls, states) in fixtures().items():
        row, col = D8[direction]
        cells = [((2, 2), elevations[0], direction, 1), ((2 + row, 2 + col), elevations[1], 0, 1)]
        setup[name] = write_fixture(root / name, cells, controls, states)
    cells = [((2, 1), 3.0, 1, 1), ((1, 2), 2.75, 4, 2), ((2, 2), 1.0, 1, 3), ((2, 3), 0.5, 0, 4)]
    controls = {
        19: 4, 21: "0.2 0.35 0.65 0.85", 23: "0.5 0.5 0.5 0.5", 30: "2 2 2 2", 65: 1,
        **dict.fromkeys((20, 22, 25, 26, 28, 29, 32, 33, 34, 35, 36), "0 0 0 0"),
    }
    states = {"two_inflows_and_outflow": ((0.125, 0.25, 0.1, 0.04), (0.0,) * 4)}
    setup["confluence"] = write_fixture(root / "confluence", cells, controls, states)
    write_json(root / "surface-fixtures.json", setup)


def run_ifx(root: Path, compiled: Path) -> None:
    from ..reference.build import COMPILER_FLAGS

    executable = root / "surface-probe"
    objects = sorted(path for path in compiled.glob("*.o") if path.name.lower() != "rri.o")
    if not objects:
        raise ValueError(f"Original RRI objects missing from {compiled}")
    with (root / "surface-build.log").open("w") as log:
        subprocess.run(
            ["ifx", *COMPILER_FLAGS["ifx"].split(), "-I", str(compiled), "-o", str(executable),
             str(root / "surface_driver.f90"), *(str(path) for path in objects)],
            cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True,
        )
    for name in json.loads((root / "surface-fixtures.json").read_text()):
        work = root / name
        with (work / "ifx.log").open("w") as log:
            subprocess.run([str(executable)], cwd=work, stdout=log, stderr=subprocess.STDOUT, check=True)


def slope_observer():
    from inspect import getsource

    import jax
    from rri import solver

    source = getsource(solver.slope_rates)
    marker = "return incident_sum(flow, edges, surface.size), flow"
    if source.count(marker) != 1:
        raise ValueError("Expected one slope observation point")
    source = source.replace(marker, marker + ", level")
    namespace = dict(vars(solver))
    exec(compile(source, "<slope observation>", "exec"), namespace)
    return jax.jit(lambda h, p, g: namespace["slope_rates"](h, p, g, return_flow=True))


def compare_fixture(work, metadata, measure_slope, slope_normal, *, infiltration_gate=False):
    import jax.numpy as jnp
    import numpy as np
    from rri import solver
    from rri.casefiles import sha256_file
    from rri.domain import load_case
    from .coupling_support import differences, read

    if any(sha256_file(work / name) != sha for name, sha in metadata["inputs"].items()):
        raise ValueError(f"Fixture inputs changed: {work}")
    case = load_case(work)
    graph = case.graph
    edges = graph.slope
    with (work / "surface-output.bin").open("rb") as stream, (work / "surface-input.bin").open("rb") as controls:
        n, lmax = read(stream, 2, "<i4")
        n_input, count = read(controls, 2, "<i4")
        if n_input != n or count != len(metadata["states"]):
            raise ValueError("Surface input dimensions differ from the captured output")
        area, = read(stream, 1)
        coords = read(stream, 2*n, "<i4").reshape(2, n).T
        down = read(stream, 4*n, "<i4").reshape(n, 4) - 1
        d8 = read(stream, n, "<i4") - 1
        diffusive = read(stream, n, "<i4") == 1
        if area != graph.area or not np.array_equal(coords, np.column_stack(np.nonzero(case.slope_index >= 0)) + 1):
            raise ValueError("Cell order or area differs")

        native_edges = [(source, target, slot) for source in range(n)
                        for slot, target in enumerate(down[source, :lmax] if diffusive[source] else (d8[source],))
                        if target >= 0 and source != target]
        f_source = np.array([edge[0] for edge in native_edges], dtype=int)
        f_target = np.array([edge[1] for edge in native_edges], dtype=int)
        slots = np.array([edge[2] for edge in native_edges], dtype=int)
        f_pairs = sorted((int(source), int(target)) for source, target in zip(f_source, f_target, strict=True))
        j_pairs = sorted(zip(edges.source.tolist(), edges.target.tolist(), strict=True))
        # Disable routing and outlet clearing for the isolated Green–Ampt call.
        isolated = graph._replace(slope=type(edges)(*(field[:0] for field in edges)),
                                  slope_outlet=np.zeros_like(graph.slope_outlet))
        if infiltration_gate and (np.any(case.forcing.rain) or graph.river_cell.size):
            raise ValueError(f"Expected no rainfall or river exchange in the isolated infiltration fixture: {work}")
        ceiling = case.params.soil_depth * case.params.porosity
        settings = solver.Settings(case.dt, case.river_dt)
        report = []
        for name in metadata["states"]:
            wet, cumulative, level, net = read(stream, 4*n).reshape(4, n)
            raw = read(controls, 2*n)
            if raw.tobytes() != np.concatenate((wet, cumulative)).tobytes():
                raise ValueError(f"Fortran did not use the saved surface inputs: {work.name}/{name}")
            per_edge = read(stream, 4*n).reshape(n, 4)
            surface_after, infiltrated, infiltration_rate = read(stream, 3*n).reshape(3, n)
            rates, discharge, water_level = measure_slope(wet, case.params, graph)
            standard_rates = slope_normal(wet, case.params, graph)
            fortran_flow = np.zeros((n, n))
            jax_flow = np.zeros((n, n))
            np.add.at(fortran_flow, (f_source, f_target), per_edge[f_source, slots])
            np.add.at(jax_flow, (edges.source, edges.target), np.asarray(discharge))
            initial = solver.initial_state(isolated, case.initial._replace(slope=wet, infiltration=cumulative))
            last, _, _ = solver.snapshot_step(initial, jnp.int32(0), isolated, case.params, case.forcing,
                                              case.gauge_river, settings)
            report.append({
                "state": name, "surface_m": wet.tolist(), "infiltrated_m": cumulative.tolist(),
                "net_rate_mps": differences(rates, net, coords), "edge_rate_mps": differences(jax_flow, fortran_flow),
                "fortran_net_mps": net.tolist(), "jax_net_mps": np.asarray(rates).tolist(),
                "fortran_edge_mps": fortran_flow.tolist(), "jax_edge_mps": jax_flow.tolist(),
                "water_surface_level_m": differences(water_level, level, coords),
                "fortran_infiltration_rate_mps": infiltration_rate.tolist(),
                "applied_infiltration_rate_mps": differences((wet-last.hs) / case.dt, infiltration_rate, coords),
                "surface_after_m": differences(last.hs, surface_after, coords),
                "cumulative_after_m": differences(last.infiltrated, infiltrated, coords),
                "fortran_cumulative_after_m": infiltrated.tolist(),
                "jax_cumulative_after_m": np.asarray(last.infiltrated).tolist(),
                "jax_observer_bitwise_equal": np.asarray(rates).tobytes() == np.asarray(standard_rates).tobytes(),
            })
            if infiltration_gate:
                report[-1]["infiltration_applied"] = {
                    "fortran": (infiltrated > cumulative).tolist(),
                    "jax": (np.asarray(last.infiltrated) > cumulative).tolist(),
                }
                if work.name == "infiltration-limits" and name.startswith("storage-ceiling-"):
                    report[-1]["initial_ceiling_behavior"] = {
                        "ceiling_m": ceiling.tolist(),
                        "starts_below": (cumulative < ceiling).tolist(),
                        "fortran_ends_above": (infiltrated > ceiling).tolist(),
                        "jax_ends_above": (np.asarray(last.infiltrated) > ceiling).tolist(),
                    }
        if stream.read(1) or controls.read(1):
            raise ValueError("Unexpected trailing surface probe input or output")
    return {"coordinates_1based": coords.tolist(), "fortran_edges": f_pairs, "jax_edges": j_pairs,
            "edges_exact_excluding_kinematic_self_edge": f_pairs == j_pairs, "results": report}


def gate_results(report, scope):
    import numpy as np

    failures = []
    for name, fixture in report.items():
        checks = {"edge_topology": fixture["edges_exact_excluding_kinematic_self_edge"]}
        if name == "confluence":
            center = fixture["coordinates_1based"].index([3, 3])
            fortran = np.asarray(fixture["results"][0]["fortran_edge_mps"])
            current = np.asarray(fixture["results"][0]["jax_edge_mps"])
            counts = [[int(np.count_nonzero(flow[:, center] > 0)), int(np.count_nonzero(flow[center] > 0))]
                      for flow in (fortran, current)]
            fixture["center_inflows_and_outflows"] = dict(zip(("fortran", "jax"), counts, strict=True))
            checks["two_inflows_and_one_outflow"] = all(count == [2, 1] for count in counts)
        fixture["checks"] = checks
        failures.extend(f"{name}: {key}" for key, passed in checks.items() if not passed)
        for row in fixture["results"]:
            row["checks"] = {
                "jax_observer_bitwise_equal": row["jax_observer_bitwise_equal"],
                "net_rate_within_tolerance": row["net_rate_mps"]["max_abs"] <= FLOW_ATOL_MPS,
                "edge_rate_within_tolerance": row["edge_rate_mps"]["max_abs"] <= FLOW_ATOL_MPS,
            }
            if scope == "S03":
                row["checks"]["water_surface_level_equal"] = row["water_surface_level_m"]["different_values"] == 0
            if scope == "I01":
                row["checks"].update(
                    surface_after_bitwise_equal=row["surface_after_m"]["different_bits"] == 0,
                    cumulative_after_bitwise_equal=row["cumulative_after_m"]["different_bits"] == 0,
                )
                if "initial_ceiling_behavior" in row:
                    ceiling = row["initial_ceiling_behavior"]
                    applied = row["infiltration_applied"]
                    if row["state"] == "storage-ceiling-below":
                        row["checks"]["below_ceiling_can_exceed_it"] = (
                            all(ceiling["starts_below"]) and all(ceiling["fortran_ends_above"])
                            and all(ceiling["jax_ends_above"])
                        )
                    else:
                        row["checks"]["at_or_above_ceiling_no_infiltration"] = (
                            not any(ceiling["starts_below"] + applied["fortran"] + applied["jax"])
                        )
            failures.extend(f"{name}/{row['state']}: {key}" for key, passed in row["checks"].items() if not passed)
    return failures


def compare(root: Path) -> dict:
    import jax
    from rri import solver

    metadata = json.loads((root / "surface-fixtures.json").read_text())
    measure_slope = slope_observer()
    slope_normal = jax.jit(solver.slope_rates)
    results = {}
    failures = []
    for scope, selector in SCOPES.items():
        names = tuple(name for name in metadata if name.startswith(selector)) if isinstance(selector, str) else selector
        if not names:
            raise ValueError(f"Missing fixtures for {scope}")
        fixtures = {
            name: compare_fixture(root / name, metadata[name], measure_slope, slope_normal,
                                  infiltration_gate=scope == "I01")
            for name in names
        }
        errors = gate_results(fixtures, scope)
        failures.extend(f"{scope}/{error}" for error in errors)
        results[scope] = {"passed": not errors, "failures": errors, "fixtures": fixtures}
    return {"failures": failures, "flow_absolute_tolerance_mps": FLOW_ATOL_MPS, "results": results}
