"""Render surface water depth from saved RRI-CUI or JAX snapshots."""

import argparse
from math import isfinite
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

from matplotlib import colormaps
from matplotlib.animation import PillowWriter
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rri.casefiles import Control, LAND_FIELDS, load_grid, schedule


def subsurface_capacity(control):
    nland = control.scalar(19)
    if not isfinite(nland) or nland < 1 or nland != int(nland):
        raise ValueError("Expected a positive land-use class count in RRI_Input.txt")
    fields = [control.values(LAND_FIELDS[name]) for name in ("soil_depth", "porosity", "ka")]
    if any(len(values) != nland for values in fields) or not np.isfinite(fields).all():
        raise ValueError("Expected finite soil depth, gammaa and ka for each land-use class")
    depth, porosity, ka = map(np.asarray, fields)
    capacity = np.where((ka > 0) & (depth > 0), depth * porosity, 0.0)
    land_switch = control.scalar(65)
    if land_switch == 0:
        return capacity[0]
    if land_switch != 1:
        raise ValueError("Expected a land-use switch of 0 or 1")
    _, land = load_grid(control.file(66))
    if not np.isfinite(land).all() or np.any(land != np.trunc(land)):
        raise ValueError("Land-use classes must be finite integers")
    # RRI assigns codes outside the configured range to the last class.
    classes = np.where((land >= 1) & (land <= nland), land, nland).astype(np.intp)
    return capacity[classes - 1]


def find_snapshots(directory, control):
    prefix = control.record(88).replace("\\", "/").rsplit("/", 1)[-1]
    cui_pattern = re.compile(re.escape(prefix) + r"(\d+)\.out")
    jax_pattern = re.compile(r"snapshot-(\d+)\.npz")
    archives = {".out": [], ".npz": []}
    for path in directory.iterdir():
        pattern = cui_pattern if path.suffix == ".out" else jax_pattern
        if path.is_file() and (match := pattern.fullmatch(path.name)):
            archives[path.suffix].append((int(match[1]), path))
    if archives[".out"] and archives[".npz"]:
        raise ValueError("Choose a directory containing only one snapshot format")
    snapshots = sorted(archives[".out"] or archives[".npz"])
    if not snapshots:
        raise ValueError(f"No {prefix}*.out or snapshot-*.npz files in {directory}")
    indices = {index for index, _ in snapshots}
    if 0 in indices or len(indices) != len(snapshots):
        raise ValueError("Snapshot numbers must be unique and start at 1 or later")
    return snapshots


def surface_frame(path, capacity, shape):
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as result:
            hs = result["hs"]
            step = result["step"].item()
        if not isinstance(step, int) or step < 1:
            raise ValueError(f"Invalid snapshot step in {path}")
    else:
        hs = np.loadtxt(path, ndmin=2)
        step = None
    if hs.ndim != 2 or hs.size == 0 or (shape is not None and hs.shape != shape):
        raise ValueError(f"Unexpected hs grid shape {hs.shape} in {path}")
    if np.ndim(capacity) and capacity.shape != hs.shape:
        raise ValueError(f"Land-use and hs grid shapes differ in {path}")
    inactive = hs == -0.1
    if not np.isfinite(hs).all() or np.any((hs < 0) & ~inactive):
        raise ValueError(f"Invalid hs values in {path}")
    surface = np.ma.array(np.maximum(hs - capacity, 0), mask=inactive)
    return surface, step


def render(case, directory, *, gif, png_dir, fps, vmax):
    destination = gif if gif is not None else png_dir
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Output already exists: {destination}")
    control = Control(case.parent if case.name == Control.filename else case)
    snapshots = find_snapshots(directory, control)
    capacity = subsurface_capacity(control)
    dt = control.scalar(11)
    if not isfinite(dt) or dt <= 0:
        raise ValueError("The external time step must be positive")
    output_steps = None
    if snapshots[0][1].suffix == ".out":
        dt, _, output_steps = schedule(control)
        if snapshots[-1][0] > len(output_steps):
            raise ValueError("An hs output number exceeds the schedule in RRI_Input.txt")

    shape, peak = None, 0.0
    times = []
    for index, path in snapshots:
        surface, step = surface_frame(path, capacity, shape)
        shape = surface.shape
        peak = max(peak, float(surface.max()) if surface.count() else 0.0)
        times.append(dt * (step if output_steps is None else output_steps[index - 1]))

    rows, cols = shape
    figure = Figure(figsize=(7, 5), dpi=110, layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    image = axis.imshow(
        np.ma.masked_all(shape), cmap=colormaps["Blues"].with_extremes(bad="#cccccc"),
        vmin=0, vmax=vmax if vmax is not None else (peak or 0.01),
        interpolation="nearest", origin="upper", extent=(0.5, cols + 0.5, rows + 0.5, 0.5),
    )
    axis.set(xlabel="Column", ylabel="Row")
    figure.colorbar(image, ax=axis, label="Water depth (m)")

    def draw(index, path, time):
        surface, _ = surface_frame(path, capacity, shape)
        image.set_data(surface)
        axis.set_title(f"Surface water depth\nTime {time / 3600:.6g} h   |   Frame {index:06d}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".rri-hs-", dir=destination.parent) as temp:
        staged = Path(temp) / destination.name
        if gif is not None:
            writer = PillowWriter(fps=fps)
            with writer.saving(figure, staged, figure.dpi):
                for (index, path), time in zip(snapshots, times, strict=True):
                    draw(index, path, time)
                    writer.grab_frame()
        else:
            staged.mkdir()
            for (index, path), time in zip(snapshots, times, strict=True):
                draw(index, path, time)
                figure.savefig(staged / f"hs_surface_{index:06d}.png")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Output already exists: {destination}")
        staged.rename(destination)
    print(f"Saved {len(snapshots)} frame(s) to {destination}")


def positive_float(value):
    number = float(value)
    if not isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite number")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="directory containing RRI_Input.txt, or that file")
    parser.add_argument("snapshots", type=Path, help="CUI ASCII output directory or JAX run directory")
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--gif", type=Path, help="write an animated GIF to this new file")
    output.add_argument("--png-dir", type=Path, help="write one PNG per snapshot into this new directory")
    parser.add_argument("--fps", type=positive_float, default=4, help="GIF playback frames per second (default: 4)")
    parser.add_argument("--vmax", type=positive_float, help="fixed color scale maximum in meters (default: series maximum)")
    args = parser.parse_args()
    if args.gif is not None and args.gif.suffix.lower() != ".gif":
        parser.error("--gif requires a .gif filename")
    try:
        render(args.case, args.snapshots, gif=args.gif, png_dir=args.png_dir, fps=args.fps, vmax=args.vmax)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
