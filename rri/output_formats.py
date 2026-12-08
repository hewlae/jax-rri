"""Write RRI-compatible outputs for a direct input run."""

from pathlib import Path
import os
from stat import S_ISREG
import tempfile

import numpy as np

from .casefiles import Control, load_grid
from .domain import grid_spacing
from .solver import initial_state, river_volume


NAMES = ('hs', 'hr', 'hg', 'qr', 'qu', 'qv', 'gu', 'gv', 'gampt_ff')


def exponential(value, width=15, digits=7):
    # Fortran Ew.d uses a 0.x mantissa, not Python's 1.x convention.
    if value == 0:
        mantissa, exponent = 0.0, 0
    else:
        exponent = int(np.floor(np.log10(abs(value)))) + 1
        mantissa = value / 10.0 ** exponent
        if round(abs(mantissa), digits) >= 1:
            mantissa /= 10
            exponent += 1
    text = f'{mantissa:.{digits}f}E{exponent:+03d}'
    return text.rjust(width) if len(text) <= width else '*' * width


def fixed(value, width=14, digits=5):
    text = f'{value:.{digits}f}'
    return text.rjust(width) if len(text) <= width else '*' * width


class OutputPlan:
    def __init__(self, input_file, case, inputs, *, overwrite=True):
        control = Control(input_file.parent, input_file=input_file, allow_external=True)
        flags = control.values(87)
        if len(flags) != 10 or any(x not in (0, 1, 2) for x in flags[:9]):
            raise ValueError('Output flags must contain nine values 0, 1 or 2 and a storage flag')
        self.flags = tuple(int(x) for x in flags[:9])
        self.overwrite = overwrite
        self.inputs = {p.resolve() for p in inputs}
        self.series_files = {}
        self.threshold = control.scalar(38)
        self.hydro = control.scalar(99) == 1
        self.observation_graph = case.graph
        if any(self.flags[4:6]):
            header, dem = load_grid(control.file(4))
            _, direction = load_grid(control.file(6))
            active = case.slope_index >= 0
            diffusion = np.asarray(control.values(20))[case.land - 1]
            indices = np.flatnonzero((diffusion == 0) & np.isin(direction[active], (0, -1)))
            dx, dy = grid_spacing(header, control.scalar(8))
            edges = case.graph.slope
            extras = (indices, indices, np.full(len(indices), dx),
                      np.full(len(indices), dy), np.ones(len(indices), dtype=bool))
            self.observation_graph = case.graph._replace(
                slope=type(edges)(*(np.concatenate((old, extra)) for old, extra in zip(edges, extras, strict=True))))
        self.targets = {}
        root = input_file.parent
        for index, (name, flag) in enumerate(zip(NAMES, self.flags, strict=True)):
            if not flag:
                continue
            if name in ('hg', 'qu', 'qv', 'gu', 'gv') and flag == 2:
                raise ValueError(f'Binary {name} output is unsupported: original output is inconsistent')
            prefix = control.record(88 + index)
            for number in range(1, len(case.snapshots) + 1):
                self.targets[(name, number)] = root / f'{prefix}{number:06d}.{ "out" if flag == 1 else "bin"}'
        self.targets[('storage', 0)] = root / control.record(97)
        if self.hydro:
            self.targets[('hydro', 0)] = root / 'hydro.txt'
            self.targets[('hydro_hr', 0)] = root / 'hydro_hr.txt'
        for path in self.targets.values():
            if path.is_symlink():
                raise ValueError(f'Output is not a regular file: {path}')
        self.targets = {key: path.resolve() for key, path in self.targets.items()}
        paths = set(self.targets.values())
        if len(paths) != len(self.targets):
            raise ValueError('Output files collide with each other')
        for p in self.targets.values():
            if p in self.inputs:
                raise ValueError(f'Output would overwrite an input: {p}')
            if any(parent in paths for parent in p.parents):
                raise ValueError(f"Output paths overlap: {p}")
        for path in self.targets.values():
            self.check_destination(path)

    def check_destination(self, path):
        try:
            status = path.lstat()
        except FileNotFoundError:
            return
        if not S_ISREG(status.st_mode):
            raise ValueError(f'Output is not a regular file: {path}')
        if not self.overwrite:
            raise FileExistsError(f'Output exists (use --overwrite to replace): {path}')
        if status.st_nlink > 1:
            if any(os.path.samestat(status, source.stat()) for source in self.inputs):
                raise ValueError(f'Output refers to an input: {path}')
            if any(other != path and other.exists() and os.path.samestat(status, other.stat())
                   for other in self.targets.values()):
                raise ValueError(f'Output files refer to the same file: {path}')

    def write(self, key, content):
        path = self.targets[key]
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp = tempfile.mkstemp(prefix='.rri-output-', dir=path.parent)
        try:
            with os.fdopen(fd, 'wb') as stream:
                stream.write(content)
                identity = os.fstat(stream.fileno())
            self.check_destination(path)
            if self.overwrite:
                os.replace(temp, path)
            else:
                os.link(temp, path)
            return identity
        finally:
            Path(temp).unlink(missing_ok=True)

    def append(self, key, content):
        if not content:
            return
        path = self.targets[key]
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, 'ab') as stream:
            status = os.fstat(stream.fileno())
            if not os.path.samestat(status, self.series_files[key]) or status.st_nlink != 1:
                raise ValueError(f'Output changed during the run: {path}')
            stream.write(content)

    def grid(self, name, index, values):
        flag = self.flags[NAMES.index(name)]
        if not flag:
            return
        if flag == 2:
            data = np.asarray(values[::-1], dtype='<f8').tobytes()
            # ifx 2025 direct-access RECL is in four-byte units; the record
            # contains binary64 values followed by padding to 16 bytes per cell.
            content = data + bytes(len(data))
        else:
            formatter = (lambda x: exponential(x, 14, 5)) if name == 'qv' else (
                lambda x: fixed(x, 14, 8 if name == 'gu' else 5))
            content = ''.join(''.join(formatter(v) for v in row) + '\n' for row in values).encode()
        self.write((name, index), content)

    def snapshot(self, case, index, state, hs, hr, qr, edge_flow):
        active = case.slope_index >= 0
        rivers = np.flatnonzero(active)[case.graph.river_cell]
        original_hr = np.where(active, 0.0, -0.1) if self.threshold >= 0 else np.full(case.shape, -0.1)
        original_hr.flat[rivers] = np.asarray(state.hr)
        original_qr = qr.copy()
        if self.threshold < 0:
            original_qr[~active] = 0
        infiltration = np.full(case.shape, -0.1)
        infiltration[active] = np.asarray(state.infiltrated)
        hg = np.where(active, 0.0, -0.1)
        zeros = np.zeros(case.shape)
        direction = np.zeros((4, active.sum()))
        if edge_flow is not None:
            edges = self.observation_graph.slope
            positions = np.column_stack(np.nonzero(active))
            delta = positions[edges.target] - positions[edges.source]
            groups = {(0, 1): 0, (1, 0): 1, (1, 1): 2, (1, -1): 3}
            for i, (src, d, kinematic) in enumerate(zip(edges.source, delta, edges.kinematic, strict=True)):
                group = 0 if kinematic else groups[tuple(d)]
                direction[group, src] = edge_flow[i]
        qu = zeros.copy(); qv = zeros.copy()
        qu[active] = (direction[0] + (direction[2] - direction[3]) / 2) * case.graph.area
        qv[active] = (direction[1] + (direction[2] + direction[3]) / 2) * case.graph.area
        for name, values in (('hs', hs), ('hr', original_hr), ('hg', hg), ('qr', original_qr),
                             ('qu', qu), ('qv', qv), ('gu', zeros), ('gv', zeros), ('gampt_ff', infiltration)):
            self.grid(name, index, values)

    def start_series(self, case):
        initial = initial_state(case.graph, case.initial)
        slope = float(np.sum(case.initial.slope) * case.graph.area)
        river = float(np.sum(np.asarray(river_volume(initial.hr, case.graph))))
        infiltration = float(np.sum(case.initial.infiltration) * case.graph.area)
        row = (0, 0, 0, 0, slope + river + infiltration, 0, slope, river, infiltration, 0)
        storage = ('storage', 0)
        self.series_files[storage] = self.write(storage, (''.join(map(exponential, row)) + '\n').encode())
        if self.hydro:
            for key in (('hydro', 0), ('hydro_hr', 0)):
                self.series_files[key] = self.write(key, b'')

    def append_series(self, case, history, times):
        rows = ((rain, 0, 0, out, storage, balance, slope, river, infiltration, 0)
                for rain, out, storage, balance, slope, river, infiltration in history.storage)
        self.append(('storage', 0), ''.join(''.join(map(exponential, row)) + '\n' for row in rows).encode())
        if self.hydro and len(times):
            stages = np.asarray(history.stage).copy()
            if self.threshold < 0:
                stages[:, case.gauge_river < 0] = -0.1
            for name, values in (('hydro', history.discharge), ('hydro_hr', stages)):
                text = ''.join(fixed(t, 12, 2) + ''.join(fixed(v) for v in row) + '\n'
                               for t, row in zip(times, values, strict=True))
                self.append((name, 0), text.encode())
