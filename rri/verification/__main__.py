"""Command line for local reference, differentiable runs, and assessment."""

import argparse
from pathlib import Path

from .cases.official import CASES, VARIANTS, prepare, require_registered_case
from .local import PROBES
from ..paths import require_data


def _registered_name(name):
    try:
        return require_registered_case(name)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def main():
    parser = argparse.ArgumentParser(prog="rri-verify")
    commands = parser.add_subparsers(dest="command", required=True)
    descriptions = {"prepare": "prepare registered cases", "fortran": "run the reference Fortran model"}
    for command in ("prepare", "fortran"):
        sub = commands.add_parser(command, help=descriptions[command])
        sub.add_argument("cases", nargs="*", type=_registered_name, metavar="CASE")
        sub.add_argument("--variants", action="store_true")
        if command == "fortran":
            sub.add_argument("--jobs", type=int, default=1)
            sub.add_argument("--prepared", type=Path, action="append", default=[])
    sub = commands.add_parser("jax", help="run a registered JAX case")
    sub.add_argument("case", type=_registered_name, metavar="CASE")
    sub.add_argument("--fortran", type=Path, metavar="RUN")
    sub.add_argument("--resume", type=Path, metavar="CHECKPOINT", help="continue a saved JAX run into a new directory")
    sub.add_argument("--max-attempts", type=int)
    sub.add_argument("--epsilon", type=float)
    sub.add_argument("--absolute-error", action="store_true", default=None)
    sub.add_argument("--step-scale", type=float)
    sub.add_argument("--river-average", choices=("legacy", "runge-kutta"))
    sub.add_argument("--river-flux-tolerance", type=float, nargs=2, metavar=("ABS_M3_S", "REL"),
                     help="also limit the embedded error of each river flux")
    sub = commands.add_parser("compare", help="compare saved JAX and Fortran runs")
    sub.add_argument("jax_run", type=Path)
    sub.add_argument("fortran_run", type=Path)
    sub.add_argument("--check", action="store_true", help="exit unsuccessfully when any parity threshold fails")
    sub = commands.add_parser("sweep", help="generate, run and check random basins with JAX and ifx")
    sub.add_argument("--seed", type=int, required=True)
    sub.add_argument("--count", type=int, required=True)
    sub.add_argument("--start", type=int, default=0)
    sub = commands.add_parser("local", help="compare internal states against a fresh ifx reference")
    sub.add_argument("probe", choices=PROBES)
    sub = commands.add_parser("sensitivity", help="measure ifx sensitivity in the A-hydraulic window")
    sub.add_argument("basin_run", type=Path)
    commands.add_parser("check", help="run numerical and gradient checks")
    sub = commands.add_parser("calibrate", help="run the fixed synthetic calibration experiment")
    sub.add_argument("--target-train", type=Path, required=True)
    sub.add_argument("--target-holdout", type=Path, required=True)
    sub = commands.add_parser("replay", help="replay the synthetic calibration with Fortran")
    sub.add_argument("calibration", type=Path)
    sub.add_argument("fortran_baseline", type=Path)
    sub.add_argument("fortran_fit", type=Path)
    args = parser.parse_args()
    try:
        data = require_data(ifx=args.command == "fortran")
    except OSError as error:
        parser.error(str(error))

    def case_path(name):
        return prepare(data, name)

    if args.command in ("jax", "check", "compare", "calibrate", "replay", "sensitivity"):
        from ..runtime import configure_jax
        configure_jax()

    if args.command in ("prepare", "fortran"):
        names = args.cases or (list(VARIANTS) if args.variants else list(CASES))
        if args.cases and args.variants:
            parser.error("Use case names or --variants")
        if args.command == "prepare":
            for name in names:
                print(case_path(name))
        else:
            from .reference.execution import run_many
            if args.jobs < 1:
                parser.error("--jobs must be positive")
            if args.prepared and (args.cases or args.variants):
                parser.error("--prepared takes the place of named cases")
            prepared = args.prepared or [case_path(name) for name in names]
            for root in prepared:
                if not root.resolve().is_relative_to(data / "cases"):
                    parser.error(f"Prepared directories must be under {data / 'cases'}")
            for result in run_many(data, prepared, args.jobs):
                print(result)
    elif args.command == "jax":
        from .simulation.execution import run_case
        print(run_case(data, args.case, args))
    elif args.command == "compare":
        from .simulation.comparison import compare_saved
        print(compare_saved(data, args.jax_run, args.fortran_run, check=args.check))
    elif args.command == "sweep":
        from .simulation.sweep import SweepError, run_sweep
        try:
            print(run_sweep(data, seed=args.seed, count=args.count, start=args.start))
        except SweepError as error:
            parser.exit(1, f"{error}\n")
    elif args.command == "local":
        from .local import run
        print(run(data, args.probe))
    elif args.command == "sensitivity":
        from .local.sensitivity import run
        print(run(data, args.basin_run))
    elif args.command == "check":
        from .checks import verify
        print(verify(data))
    elif args.command == "calibrate":
        from .checks.calibration import calibrate
        print(calibrate(data, case_path, args.target_train, args.target_holdout))
    else:
        from .checks.calibration import check_replay
        print(check_replay(data, args.calibration, args.fortran_baseline, args.fortran_fit))


if __name__ == "__main__":
    main()
