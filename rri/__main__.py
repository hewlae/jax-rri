"""Run an RRI input file."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(prog="rri")
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("run", help="run an input file directly")
    sub.add_argument("input", nargs="?", type=Path, default=Path("RRI_Input.txt"),
                     help="input file (default: ./RRI_Input.txt)")
    sub.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=True,
                     help="replace existing RRI-format output files (default: overwrite)")
    args = parser.parse_args()
    from .runtime import configure_jax
    configure_jax()
    from .execution import DirectInputError, run_input
    try:
        run_input(args.input, overwrite=args.overwrite)
    except DirectInputError as error:
        parser.error(str(error))
    except (ArithmeticError, OSError) as error:
        parser.exit(1, f"rri: error: {error}\n")


if __name__ == "__main__":
    main()
