from hashlib import sha256
import json
from pathlib import Path

import pytest

from rri.casefiles import fingerprint, inventory
from rri.runtime import configure_jax
from rri.verification.local import PROBES, SOURCE_SHA256, river, rk, surface
from rri.verification.reference.records import output_records
from rri.verification.reference.build import VERSION


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def test_river_fortran_reference(tmp_path):
    fixture = FIXTURES / "river-reference.json"
    reference = json.loads(fixture.read_text(encoding="utf-8"))
    assert reference["probe"] == "R02"
    assert reference["reference_version"] == VERSION
    cases = reference["cases"]
    assert [name for name, *_ in cases] == [name for name, *_ in river._cases()]
    assert len(cases) == 345
    binaries = {
        "boundary-input.bin": river._input_bytes(),
        "boundary-output.bin": b"".join(river._OUTPUT_RECORD.pack(*recorded) for _, recorded, _ in cases),
        "boundary-quiet.bin": b"".join(river._OUTPUT_RECORD.pack(*quiet) for _, _, quiet in cases),
    }
    for name, raw in binaries.items():
        assert sha256(raw).hexdigest() == reference["sha256"][name], name
        (tmp_path / name).write_bytes(raw)

    configure_jax()
    report = river.compare(tmp_path)
    assert report["fortran_observer_bitwise_equal"]
    assert report["failures"] == []


@pytest.mark.parametrize("probe,module", [("surface", surface), ("rk", rk)])
def test_synthetic_fortran_reference(tmp_path, probe, module):
    reference = json.loads((FIXTURES / f"{probe}-reference.json").read_text(encoding="utf-8"))
    assert reference["probe"] == probe
    assert reference["checks"] == list(PROBES[probe])
    assert reference["reference_version"] == VERSION
    assert reference["build"]["source_sha256"] == SOURCE_SHA256
    module.write_inputs(tmp_path)
    assert fingerprint(inventory(tmp_path)) == reference["inputs_sha256"]
    layouts = output_records(probe, tmp_path)
    assert reference["outputs"].keys() == layouts.keys()
    for name, records in layouts.items():
        output = reference["outputs"][name]
        raw = b"".join(record.pack(*row) for record, row in zip(records, output["rows"], strict=True))
        assert sha256(raw).hexdigest() == output["sha256"], name
        (tmp_path / name).write_bytes(raw)

    configure_jax()
    report = module.compare(tmp_path)
    assert report["failures"] == []
