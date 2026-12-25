"""Export only numeric records from synthetic surface and RK probes."""

import argparse
import json
from pathlib import Path
import re
import tempfile

from rri.casefiles import fingerprint, inventory, sha256_file
from rri.verification.local import PROBES, SOURCE_SHA256, rk, surface
from rri.verification.reference.build import COMPILER_FLAGS, VERSION


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validated_run(root, probe):
    reference = json.loads((root / "reference.json").read_text(encoding="utf-8"))
    comparison = json.loads((root / "comparison.json").read_text(encoding="utf-8"))
    require(
        comparison["probe"] == probe
        and comparison["checks"] == list(PROBES[probe])
        and comparison["status"] == "passed"
        and comparison["result"]["failures"] == []
        and comparison["reference_version"] == VERSION
        and comparison["reference"] == reference,
        f"Expected a successful {probe} comparison of this reference run",
    )
    compiler = re.fullmatch(r"(ifx \(IFX\) [0-9]+\.[0-9]+\.[0-9]+)(?: [0-9]{8})?", reference["compiler"])
    require(
        compiler is not None
        and reference["flags"] == COMPILER_FLAGS["ifx"]
        and type(reference["omp_threads"]) is int
        and reference["omp_threads"] == 1
        and reference["source_sha256"] == SOURCE_SHA256
        and re.fullmatch(r"sha256:[0-9a-f]{64}", reference["image"])
        and re.fullmatch(r"[0-9a-f]{64}", reference["objects_sha256"]),
        "Unexpected ifx build metadata",
    )
    build = {
        "compiler": compiler[1],
        **{key: reference[key] for key in ("flags", "omp_threads", "image", "source_sha256", "objects_sha256")},
    }
    return comparison, reference["files"], build


def export(root, probe):
    from rri.verification.reference.records import output_records

    comparison, files, build = validated_run(root, probe)
    module = {"rk": rk, "surface": surface}[probe]
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        module.write_inputs(work)
        inputs = inventory(work)
        layouts = output_records(probe, work)
    driver = "driver.f90" if probe == "rk" else "surface_driver.f90"
    require(comparison["inputs"] == {**inputs, driver: files[driver]}, "Unexpected prepared inputs")
    for name, digest in comparison["inputs"].items():
        require(sha256_file(root / name) == files[name] == digest, f"Changed input: {name}")

    outputs = {}
    for name, records in layouts.items():
        data = (root / name).read_bytes()
        require(sha256_file(root / name) == files[name], f"Changed output: {name}")
        require(len(data) == sum(record.size for record in records), f"Invalid output length: {name}")
        rows = []
        offset = 0
        for record in records:
            rows.append(record.unpack_from(data, offset))
            offset += record.size
        outputs[name] = {"sha256": files[name], "rows": rows}

    header = {
        "probe": probe, "checks": PROBES[probe], "reference_version": VERSION,
        "attribution": {
            "original_copyright": "The original RRI Model Program is copyright Public Works Research Institute (ICHARM).",
            "modified_program": f"Synthetic results from RRI-CUI {VERSION} modified for the {probe} comparison.",
            "redistribution": "Retain the original copyright attribution and modified-program provenance when publishing or redistributing results.",
            "terms": "https://www.pwri.go.jp/icharm/research/rri/rri_contract_j.html",
            "license_scope": "These calculation results are outside the scope of Apache-2.0.",
        },
        "build": build, "inputs_sha256": fingerprint(inputs),
    }
    rows = [f'    {json.dumps(k)}: {json.dumps(v, allow_nan=False)}' for k, v in outputs.items()]
    return (json.dumps(header, indent=2).removesuffix("\n}") + ',\n  "outputs": {\n'
            + ",\n".join(rows) + "\n  }\n}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", choices=("surface", "rk"))
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    try:
        print(export(args.run_dir, args.probe))
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
