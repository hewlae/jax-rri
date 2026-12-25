"""Input and output preflight tests using fixtures generated in the test directory."""

import os
import re

import pytest

from rri.casefiles import Control, inventory
from rri.domain import load_case
from rri.output_formats import OutputPlan
from rri.verification.cases.synthetic import write_coupled_basin


@pytest.fixture
def input_control(tmp_path):
    write_coupled_basin(tmp_path)
    return Control(tmp_path)


@pytest.mark.parametrize(("line", "values", "message"), [
    (46, (1,), "JAX solver does not support river geometry files"),
    (57, (1, 0), "JAX solver does not support stage boundary"),
    (61, (1, 0), "JAX solver does not support discharge boundary"),
    (68, (1,), "JAX solver does not support dam"),
    (71, (1,), "JAX solver does not support diversion"),
    (74, (1,), "JAX solver does not support evapotranspiration"),
    (80, (1,), "JAX solver does not support river length files"),
    (83, (1,), "JAX solver does not support river sections"),
    (32, (1,), "JAX solver does not support groundwater"),
    (51, (1, 1, 1, 1), "Groundwater initialization is unsupported"),
    (28, (1e-6,), "Fortran prohibits simultaneous Green-Ampt and lateral conductivity in a cell"),
])
def test_unsupported_inputs_fail_during_case_loading(input_control, line, values, message):
    root = input_control.path.parent
    assert load_case(root).steps > 0
    input_control.set(line, *values)
    input_control.save()
    before = inventory(root)
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        load_case(root)
    assert inventory(root) == before


@pytest.mark.parametrize(("kind", "message"), [
    ("input", "Output would overwrite an input"),
    ("symlink", "Output is not a regular file"),
    ("hardlink", "Output refers to an input"),
    ("collision", "Output files collide with each other"),
    ("directory", "Output is not a regular file"),
])
def test_output_preflight_preserves_inputs(input_control, kind, message):
    root = input_control.path.parent
    target = root / "storage.dat"
    source = input_control.file(3)
    if kind == "input":
        target = source
    elif kind == "symlink":
        target.symlink_to(source)
    elif kind == "hardlink":
        os.link(source, target)
    elif kind == "collision":
        target = root / "out" / "hs_000001.out"
    elif kind == "directory":
        target.mkdir()
    input_control.set(97, target.relative_to(root))
    input_control.save()
    before = inventory(root)
    inputs = set()
    case = load_case(root, input_files=inputs)
    with pytest.raises(ValueError, match=f"^{re.escape(message)}"):
        OutputPlan(input_control.path, case, inputs)
    assert inventory(root) == before
