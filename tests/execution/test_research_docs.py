"""Keep the research guide runnable and its reference aligned with the public API."""

import inspect
from pathlib import Path
import re

from rri import research
from rri.runtime import configure_jax
from rri.verification.cases.synthetic import write_coupled_basin


DOCS = Path(__file__).resolve().parents[2] / "docs"


def call_signature(function):
    """Match the call shown to readers, omitting self and type annotations."""
    signature = inspect.signature(function)
    parameters = [p.replace(annotation=p.empty) for p in signature.parameters.values()
                  if p.name != "self"]
    call = signature.replace(parameters=parameters, return_annotation=signature.empty)
    return f"{function.__name__}{call}"


def test_reference_covers_research_api():
    reference = (DOCS / "research/reference.md").read_text()
    sections = dict(re.findall(r"^## (\w+)\n(.*?)(?=^## |\Z)", reference, re.M | re.S))
    assert sections.keys() == set(research.__all__)
    for name, section in sections.items():
        obj = getattr(research, name)
        assert inspect.getdoc(obj), name
        if inspect.isfunction(obj):
            assert call_signature(obj) in section
            continue

        fields = {key for key in obj.__annotations__ if not key.startswith("_")}
        methods = {}
        for key, member in vars(obj).items():
            if key.startswith("_"):
                continue
            if isinstance(member, property):
                fields.add(key)
            elif inspect.isfunction(member):
                methods[key] = member
        assert set(re.findall(r"^\| `(\w+)` \|", section, re.M)) == fields, name
        assert set(re.findall(rf"^### {name}\.(\w+)$", section, re.M)) == methods.keys()
        for method in methods.values():
            assert call_signature(method) in section
            assert inspect.getdoc(method), method.__qualname__


def python_examples(path):
    blocks = re.findall(r"^```python\n(.*?)^```$", path.read_text(), re.M | re.S)
    return [compile(block, f"{path} (example {i})", "exec") for i, block in enumerate(blocks, 1)]


def test_quickstart_output(capsys):
    configure_jax()
    path = DOCS / "research.md"
    example, = python_examples(path)
    expected, = re.findall(r"^```text\n(.*?)^```$", path.read_text(), re.M | re.S)
    exec(example, {})
    assert capsys.readouterr().out == expected


def test_how_to_recipes_run_independently(tmp_path, monkeypatch):
    configure_jax()
    monkeypatch.chdir(tmp_path)
    write_coupled_basin(tmp_path / "my-case")
    setup, *recipes = python_examples(DOCS / "research/how-to.md")
    assert recipes
    namespace = {}
    exec(setup, namespace)
    for recipe in recipes:
        exec(recipe, namespace.copy())
