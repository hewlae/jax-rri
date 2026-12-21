"""Export the Fortran results from a completed R02 comparison to stdout."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from rri.casefiles import sha256_file
from rri.verification.local import PROBES, SOURCE_SHA256, river
from rri.verification.reference import COMPILER_FLAGS, VERSION


def require(condition, message):
    if not condition:
        raise ValueError(message)


def export(root):
    reference = json.loads((root / "reference.json").read_text(encoding="utf-8"))
    comparison = json.loads((root / "comparison.json").read_text(encoding="utf-8"))
    require(
        comparison["probe"] == "river"
        and comparison["checks"] == list(PROBES["river"])
        and comparison["status"] == "passed"
        and comparison["reference_version"] == VERSION
        and comparison["reference"] == reference,
        "Expected a successful R02 comparison of this reference run",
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
    input_name, recorded_name, quiet_name = "boundary-input.bin", "boundary-output.bin", "boundary-quiet.bin"
    files = reference["files"]
    prepared = {name: files[name] for name in (input_name, "driver.f90", "record-river.f90")}
    encoded_input = (root / input_name).read_bytes()
    require(encoded_input == river._input_bytes(), "Unexpected R02 synthetic input")
    require(
        comparison["inputs"] == prepared
        and sha256(river._DRIVER.encode("ascii")).hexdigest() == prepared["driver.f90"]
        and all(sha256_file(root / name) == digest for name, digest in prepared.items()),
        "Prepared R02 inputs disagree with the reference inventory",
    )

    cases = river._cases()
    result = comparison["result"]
    require(
        result["failures"] == []
        and result["fortran_observer_bitwise_equal"] is True
        and result["cases"].keys() == {name for name, *_ in cases},
        "Incomplete or unsuccessful R02 comparison results",
    )
    recorded, quiet = (river._read_output(root / name, len(cases)) for name in (recorded_name, quiet_name))
    binaries = {input_name: encoded_input, recorded_name: recorded, quiet_name: quiet}
    digests = {name: sha256(raw).hexdigest() for name, raw in binaries.items()}
    for name, digest in digests.items():
        require(files[name] == digest, f"Unexpected SHA-256 for {name}")

    record = river._OUTPUT_RECORD
    rows = []
    for index, (case, observed, unobserved) in enumerate(zip(
        cases, record.iter_unpack(recorded), record.iter_unpack(quiet), strict=True
    )):
        name, diffusion, bed, volume = case
        row = result["cases"][name]
        start = index * record.size
        end = start + 6 * 8  # Flow and net rate are the first six binary64 fields.
        require(
            row["diffusion"] == list(diffusion)
            and row["bed_m"] == list(bed)
            and row["volume_m3"] == list(volume)
            and row["interior_flow_m3s"]["fortran"] == observed[0]
            and row["interior_gradient"]["fortran"] == observed[6]
            and row["donor_fortran"] == list(observed[12:14])
            and row["wet_fortran"] == [depth > 0 for depth in observed[9:11]]
            and recorded[start:end] == quiet[start:end],
            f"Reference records disagree with the R02 comparison for {name}",
        )
        rows.append(json.dumps([name, observed, unobserved], separators=(",", ":"), allow_nan=False))

    # Publish only selected build fields and the synthetic results.
    metadata = {
        "probe": "R02",
        "attribution": {
            "original_copyright": "The copyright of the original RRI Model Program belongs to the Public Works Research Institute (ICHARM).",
            "modified_program": (
                f"These synthetic results include calculations from RRI-CUI {VERSION} modified to record "
                "river observations (recorded), alongside the uninstrumented river routine (quiet)."
            ),
            "redistribution": "When publishing or redistributing these results, retain both the original copyright attribution and the modified-program provenance.",
            "terms": "https://www.pwri.go.jp/icharm/research/rri/rri_contract_j.html",
            "license_scope": "These calculation results are outside the scope of Apache-2.0.",
        },
        "reference_version": VERSION,
        "build": {
            "compiler": compiler[1],
            **{key: reference[key] for key in ("flags", "omp_threads", "image", "source_sha256", "objects_sha256")},
        },
        "sha256": digests,
        "case_fields": ["name", "recorded", "quiet"],
        "output_fields": ["flow_m3s[3]", "net_rate_m3s[3]", "gradient[3]", "effective_depth_m[3]", "donor[3]"],
    }
    header = json.dumps(metadata, indent=2, ensure_ascii=False).removesuffix("\n}")
    return header + ',\n  "cases": [\n    ' + ",\n    ".join(rows) + "\n  ]\n}\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    try:
        payload = export(args.run_dir)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    sys.stdout.buffer.write(payload.encode("utf-8"))


if __name__ == "__main__":
    main()
