"""Read and validate RRI 1.4.2 input files."""

from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import tempfile

import numpy as np


ATTRIBUTION = "The original RRI model is copyright ICHARM, Public Works Research Institute."
LAND_FIELDS = {
    "diffusion": 20, "slope_n": 21, "soil_depth": 22, "porosity": 23,
    "ksv": 25, "suction": 26, "ka": 28, "matrix_porosity": 29, "beta": 30,
    "ksg": 32, "gammag": 33, "kg0": 34, "fg": 35, "rgl": 36,
}


def sha256_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def inventory(root):
    return {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(root.rglob("*")) if path.is_file()
    }


def fingerprint(records):
    return sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(path)


def number(token):
    return float(token.lower().replace("d", "e"))


class Control:
    """Numbered records in the canonical CUI 1.4.2 input layout."""

    filename = "RRI_Input.txt"

    def __init__(self, root, *, input_file=None, allow_external=False, input_files=None):
        self.path = Path(input_file) if input_file is not None else root / self.filename
        self.allow_external = allow_external
        self.input_files = input_files
        if input_files is not None:
            input_files.add(self.path.resolve())
        self.lines = self.path.read_text().splitlines()
        if len(self.lines) < 100 or self.lines[0].strip() != "RRI_Input_Format_Ver1_4_2":
            raise ValueError(f"Unsupported control file layout: {self.path}")

    def tokens(self, line):
        return self.lines[line - 1].split("#", 1)[0].split()

    def values(self, line):
        return [number(token) for token in self.tokens(line)]

    def scalar(self, line):
        value, = self.values(line)
        return value

    def record(self, line):
        return self.lines[line - 1].strip()

    def file(self, line):
        path = (self.path.parent / self.record(line)).resolve()
        if not self.allow_external and not path.is_relative_to(self.path.parent.resolve()):
            raise ValueError(f"Case file escapes the case root: {path}")
        if self.input_files is not None:
            self.input_files.add(path)
        return path

    def set(self, line, *values):
        _, sep, comment = self.lines[line - 1].partition("#")
        content = " ".join(format(value, ".17g") if isinstance(value, float) else str(value) for value in values)
        self.lines[line - 1] = content + (f"   #{comment}" if sep else "")

    def save(self):
        self.path.write_text("\n".join(self.lines) + "\n")


def load_grid(path):
    with path.open() as stream:
        fields = [next(stream).split() for _ in range(6)]
        header = {key.lower(): number(value) for key, value in fields}
        values = np.loadtxt((line.replace(",", " ") for line in stream), ndmin=2)
    if values.shape != (header["nrows"], header["ncols"]):
        raise ValueError(f"Grid dimensions do not match its header: {path}")
    return header, values


def rain_frames(path):
    with path.open("rb") as stream:
        while header := stream.readline():
            if not header.strip():
                continue
            timestamp, columns, rows = map(int, header.split())
            blocks = []
            count = 0
            while count < rows * columns:
                line = stream.readline()
                if not line:
                    raise ValueError(f"Incomplete rainfall frame at {timestamp}")
                blocks.append(line)
                count += len(line.split())
            if count != rows * columns:
                raise ValueError(f"Wrong rainfall grid size at {timestamp}")
            yield timestamp, np.fromstring(b" ".join(blocks), sep=" ").reshape(rows, columns)


def schedule(control):
    dt = int(control.scalar(11))
    outputs = int(control.scalar(13))
    if dt <= 0 or outputs <= 0:
        raise ValueError("Time step and snapshot count must be positive")
    count = int(control.scalar(10)) * 3600 // dt
    interval = max(1.0, count / outputs)
    snapshots = np.floor(np.arange(1, count + 1) * interval + 0.5).astype(int)
    snapshots = snapshots[snapshots <= count]
    return dt, count, snapshots


def validate_case(root, *, input_file=None, allow_external=False, input_files=None):
    control = Control(root, input_file=input_file, allow_external=allow_external, input_files=input_files)
    for line in (3, 4, 5, 6):
        if not control.file(line).is_file():
            raise FileNotFoundError(control.file(line))
    dt, count, snapshots = schedule(control)
    if dt <= 0 or count <= 0 or len(snapshots) == 0 or not math.isfinite(control.scalar(18)):
        raise ValueError("Invalid simulation settings")
    return control
