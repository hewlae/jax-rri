"""Regenerate local ifx/JAX exchange and rainfall parity probes."""
import json
import os
from pathlib import Path
import subprocess

RAIN_TRIALS = ("calendar", "retry")
_SOURCE_HASHES = {
    "RRI.f90": "c1471801a5ae88580617228bd121c27650971548b0774ce4984a77f48879cb6c",
    "RRI_RivSlo.f90": "b564de146d4e1b076922a3c57f64a464445259960625dbad46f2d62170ecf000",
}


def prepare(root: Path, source: Path) -> None:
    from rri.casefiles import inventory, sha256_file, write_json

    from .coupling_exchange import prepare_exchange
    from .coupling_rain import prepare_rain

    for name, expected in _SOURCE_HASHES.items():
        if sha256_file(source / name) != expected:
            raise ValueError(f"Unexpected original RRI source for coupling instrumentation: {name}")
    prepare_exchange(root, source)
    prepare_rain(root, source)
    write_json(root / "fixture-inputs.json", {
        name: inventory(root / name)
        for name in ("exchange", "zero-head", *RAIN_TRIALS, *(name + "-quiet" for name in RAIN_TRIALS))
    })


def run_ifx(root: Path, compiled: Path) -> None:
    root = root.resolve()
    compiled = compiled.resolve()
    compiled_objects = sorted(compiled.glob("*.o"))
    exchange = root / "exchange"
    common = [obj for obj in compiled_objects if obj.name != "RRI.o"]
    exchange_objects = [obj for obj in common if obj.name != "RRI_RivSlo.o"]
    flags = ("-O3", "-qopenmp")
    env = os.environ | {"OMP_NUM_THREADS": "1", "TZ": "UTC"}

    with (root / "coupling-ifx.log").open("wb") as log:
        def build(*args, cwd=root):
            subprocess.run(["ifx", *flags, *args], cwd=cwd, env=env, check=True,
                           stdout=log, stderr=subprocess.STDOUT)

        def execute(executable, work):
            with (work / (executable.name + ".log")).open("wb") as output:
                subprocess.run([executable], cwd=work, env=env, check=True,
                               stdout=output, stderr=subprocess.STDOUT)

        build(f"-I{compiled}", "-c", "driver.f90", "-o", "driver.o", cwd=exchange)
        build(f"-I{compiled}", "-c", "observed.f90", "-o", "observed.o", cwd=exchange)
        build("-o", "exchange-quiet", "driver.o", *common, cwd=exchange)
        build("-o", "exchange-observed", "driver.o", *exchange_objects, "observed.o", cwd=exchange)
        execute(exchange / "exchange-quiet", exchange)
        (exchange / "exchange-output.bin").rename(exchange / "exchange-quiet.bin")
        for work in (exchange, root / "zero-head"):
            execute(exchange / "exchange-observed", work)

        for mode in ("observed", "quiet"):
            stem = f"rain-{mode}"
            build(f"-I{compiled}", "-c", f"{stem}.f90", "-o", f"{stem}.o")
            executable = root / f"run-{stem}"
            build("-o", executable, f"{stem}.o", *common)
            for name in RAIN_TRIALS:
                execute(executable, root / (name if mode == "observed" else name + "-quiet"))


def compare(root: Path) -> dict:
    from rri.casefiles import sha256_file

    from .coupling_exchange import check_exchange
    from .coupling_rain import check_rain, check_rain_observers, compare_rain, differentiate_retry

    inputs = json.loads((root / "fixture-inputs.json").read_text())
    for name, files in inputs.items():
        for path, digest in files.items():
            if sha256_file(root / name / path) != digest:
                raise ValueError(f"Coupling input changed: {name}/{path}")

    checks = {scope: check_exchange(root, scope) for scope in ("X01", "X02")}
    rain = {}
    for mode in ("forward", "adjoint"):
        rain[mode] = {
            name: compare_rain(root, name, root / name / f"{mode}.npz", adjoint=mode == "adjoint")
            for name in RAIN_TRIALS
        }
    derivative = differentiate_retry(root)
    failures = check_rain(rain["forward"], rain["adjoint"], derivative)
    failures.extend(check_rain_observers(rain["forward"], rain["adjoint"]))
    checks["F01"] = {**rain, "reverse_derivative": derivative, "failures": failures}
    for check in checks.values():
        check["passed"] = not check["failures"]
    return {**checks, "failures": [
        f"{scope}: {failure}" for scope, check in checks.items() for failure in check["failures"]
    ]}
