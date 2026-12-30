"""Differentiable gauge series on contiguous windows of a prepared RRI case."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from operator import index as integer_index
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .domain import Case, Initial, load_case
from .execution import check_state
from .runtime import configure_jax
from .solver import Settings, State, initial_state, river_storage_area, river_volume, trajectory

__all__ = ["prepare", "Model", "Restart", "Window"]


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Restart:
    """Full state and inputs at an absolute step boundary.

    adjustment_volume is the signed external volume (m³) since initialization.
    state.initial_storage is the effective balance reference: storage at
    initialization plus adjustment_volume. Rain and outflow exclude adjustments.
    """

    state: State
    slope_factor: jax.Array
    rain: jax.Array
    ok: jax.Array
    adjustment_volume: jax.Array
    river_dt: int = field(metadata={"static": True})
    next_step: int = field(metadata={"static": True})
    _model: "Model" = field(metadata={"static": True}, repr=False)

    @property
    def river_depth(self):
        """Current depth (m) at all river cells in model.river_cells order."""
        return self.state.hr

    def check(self, *values):
        """After JAX transformations, reject failed runs and nonfinite loss or gradients."""
        check_state(self.state)
        if self.state.min_step_accepts:
            raise ArithmeticError("Minimum step accepted above tolerance")
        if not self.ok:
            raise ArithmeticError("Invalid research inputs or nonfinite simulation results")
        if not all(np.isfinite(x).all() for x in jax.tree.leaves(values)):
            raise ArithmeticError("Nonfinite objective or derivative")


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Window:
    """Step-mean discharge (m³/s) and end depth (m), indexed by time and gauge."""

    end: Restart
    time_seconds: jax.Array
    discharge: jax.Array
    stage: jax.Array
    storage: jax.Array

    def check(self, *values):
        """Check this window and any supplied objective or derivative values."""
        self.end.check(*values)


@dataclass(frozen=True, eq=False)
class Model:
    """Fixed geometry, times and gauge order. Close over this object in jax.jit."""

    _case: Case = field(repr=False)
    gauge_names: tuple[str, ...]
    _gauges: jax.Array
    _limit: int

    @property
    def steps(self):
        return self._case.steps

    @property
    def dt(self):
        return self._case.dt

    @property
    def river_depth(self):
        """Default initial depth (m), in river-cell order."""
        return jnp.asarray(self._case.initial.river)

    @property
    def rain(self):
        """Default rainfall (m/s), indexed by input frame and active cell."""
        return jnp.asarray(self._case.forcing.rain)

    @property
    def rain_times(self):
        """Rain frame times (seconds from the start of the case)."""
        return jnp.asarray(self._case.forcing.times)

    @property
    def slope_cells(self):
        """One-based (row, column) pairs in active slope order."""
        return jnp.asarray(np.argwhere(self._case.slope_index >= 0) + 1)

    @property
    def d8_downstream(self):
        """Zero-based indices into slope_cells, or -1 at outlets and missing links."""
        if self._case.d8_downstream is None:
            raise ValueError("This case does not include D8 flow directions")
        return jnp.asarray(self._case.d8_downstream)

    @property
    def river_cells(self):
        """One-based (row, column) pairs in river order, including outlets."""
        return self.slope_cells[self._case.graph.river_cell]

    @property
    def river_storage_area(self):
        """Effective storage area (m²) in river order."""
        return jnp.asarray(river_storage_area(self._case.graph))

    @property
    def river_outlet(self):
        """Boolean mask of outlets in river order."""
        return jnp.asarray(self._case.graph.river_outlet)

    def start(self, *, slope_factor=1.0, river_depth=None, rain=None, river_dt=None) -> Restart:
        """Initialize at step zero. Use a scalar or one multiplier per slope cell."""
        return self._initialize(None, slope_factor, river_depth, rain, river_dt)

    def start_from(self, end: Restart, *, slope_factor=None, river_depth=None,
                   rain=None, river_dt=None) -> Restart:
        """Begin a new balance period at end.next_step, retaining unspecified inputs.

        Keep slope depth, accumulated infiltration and the absolute forcing clock.
        Reset cumulative fluxes, adjustments, extrema and diagnostics. Prior failure
        remains invalid. Gradients propagate through the inherited state.
        """
        self._check_restart(end)
        return self._initialize(end, slope_factor, river_depth, rain, river_dt)

    def _initialize(self, end, slope_factor, river_depth, rain, river_dt):
        case = self._case
        if end is None:
            step, ok = 0, jnp.bool_(True)
            initial = case.initial
            dt = case.river_dt
            if rain is None:
                rain = self.rain
        else:
            step, ok = end.next_step, end.ok
            initial = Initial(end.state.hs, end.state.hr, end.state.infiltrated)
            dt = end.river_dt
            if slope_factor is None:
                slope_factor = end.slope_factor
        if river_dt is not None:
            dt = river_dt
        if type(dt) is not int or dt <= 0:
            raise ValueError("river_dt must be a positive static integer in seconds")

        factor = _input("slope_factor", slope_factor, (), case.params.slope_n.shape)
        ok &= jnp.all(jnp.isfinite(factor) & (factor > 0))
        roughness = case.params.slope_n * factor
        ok &= jnp.all(jnp.isfinite(roughness) & (roughness > 0))
        if rain is None:
            # The inherited full forcing was already checked at initialization.
            rates = end.rain
        else:
            rates = _input("rain", rain, case.forcing.rain.shape)
            ok &= jnp.all(jnp.isfinite(rates) & (rates >= 0))
        if river_depth is not None:
            initial = initial._replace(river=_input("river_depth", river_depth, case.initial.river.shape))
        initial = jax.tree.map(jnp.asarray, initial)
        ok &= self._valid_depth(initial.river, step)
        state = initial_state(case.graph, initial)
        ok &= jnp.isfinite(state.initial_storage)
        return Restart(state, factor, rates, ok, jnp.zeros_like(state.initial_storage), dt, step, self)

    def _valid_depth(self, depth, step):
        valid = jnp.all(jnp.isfinite(depth) & (depth >= 0))
        if step > 0:
            valid &= jnp.all(~self.river_outlet | (depth == 0))
        return valid

    def adjust_river_depth(self, end: Restart, *, river_depth) -> tuple[Restart, jax.Array]:
        """Replace river depths at the same time and return signed added volume (m³).

        Retain fluxes and diagnostics. A positive increment adds external water
        to the balance reference. Invalid updates return ok=False and a NaN delta.
        """
        self._check_restart(end)
        graph = self._case.graph
        depth = _input("river_depth", river_depth, end.state.hr.shape)
        volume = river_volume(depth, graph)
        delta = jnp.sum(volume - river_volume(end.state.hr, graph))
        total = end.adjustment_volume + delta
        reference = end.state.initial_storage + delta
        ok = (end.ok & self._valid_depth(depth, end.next_step)
              & jnp.isfinite(jnp.sum(volume)) & jnp.isfinite(total) & jnp.isfinite(reference))
        state = end.state._replace(hr=depth, initial_storage=reference)
        return replace(end, state=state, adjustment_volume=total, ok=ok), jnp.where(ok, delta, jnp.nan)

    def _check_restart(self, end):
        if not isinstance(end, Restart):
            raise ValueError("Expected a Restart from this model")
        if end._model is not self:
            raise ValueError("Restart belongs to a different prepared model")
        if type(end.next_step) is not int or not 0 <= end.next_step <= self.steps:
            raise ValueError("Invalid restart step")

    def run(self, start: Restart, stop: int, *, adjoint=False) -> Window:
        """Run [start.next_step, stop). Keep stop and adjoint static under JIT."""
        self._check_restart(start)
        first = start.next_step
        if type(stop) is not int or not first < stop <= self.steps:
            raise ValueError("Expected static integer steps 0 <= next_step < stop <= model.steps")
        if type(adjoint) is not bool:
            raise ValueError("adjoint must be a static boolean")
        case = self._case
        params = case.params._replace(slope_n=case.params.slope_n * start.slope_factor)
        forcing = case.forcing._replace(rain=start.rain)
        settings = Settings(case.dt, start.river_dt, limit=self._limit, adjoint=adjoint)
        steps = jnp.arange(first, stop, dtype=jnp.int32)
        state, obs = trajectory(start.state, steps, case.graph, params, forcing, self._gauges, settings)
        ok = start.ok & ~state.step_limit_hit & (state.min_step_accepts == 0)
        for array in (*state, *obs):
            ok &= jnp.all(jnp.isfinite(array))
        for depth in (state.hs, state.hr, state.infiltrated):
            ok &= jnp.all(depth >= -1e-12)
        end = replace(start, state=state, ok=ok, next_step=stop)
        times = (steps.astype(jnp.int64) + 1) * case.dt
        return Window(end, times, *(jnp.where(ok, array, jnp.nan) for array in obs))


def prepare(source, *, gauges=None, limit=Settings.limit) -> Model:
    """Select river gauges in order from a control file or loaded Case.

    Pass names from the case, or a mapping of names to one-based (row, column)
    pairs. Explicit locations can introduce new names but cannot move existing ones.
    """
    configure_jax()
    if isinstance(source, Case):
        # A later mutation of the caller's Case must not change a restart or JIT closure.
        case = deepcopy(source)
    else:
        path = Path(source).absolute()
        # Use the same path resolution as "rri run", including shared input directories.
        case = load_case(path.parent, input_file=path, allow_external=True)
    if type(limit) is not int or limit <= 0:
        raise ValueError("limit must be a positive integer")
    if isinstance(gauges, str):
        gauges = (gauges,)
    names = tuple(case.gauge_names if gauges is None else gauges)
    if not names or not all(isinstance(name, str) and name.strip() for name in names):
        raise ValueError("Expected nonempty gauge names")
    if len(set(names)) != len(names):
        raise ValueError("Expected nonempty, distinct gauge names")
    explicit = isinstance(gauges, Mapping)
    if explicit:
        reaches = {cell: i for i, cell in enumerate(case.graph.river_cell)}
    indices = []
    for name in names:
        count = case.gauge_names.count(name)
        if count > 1 or (not explicit and not count):
            raise ValueError(f"Unknown or ambiguous gauge: {name}")
        known = case.gauge_river[case.gauge_names.index(name)] if count else None
        if explicit:
            index = _gauge_index(case, reaches, name, gauges[name])
            if known is not None and known != index:
                raise ValueError(f"Gauge location conflicts with the input file: {name}")
            if index in indices:
                raise ValueError(f"Duplicate gauge location: {name}")
        else:
            index = known
        if not 0 <= index < len(case.graph.river_cell) or case.graph.river_outlet[index]:
            raise ValueError(f"Expected an interior river gauge: {name}")
        indices.append(index)
    return Model(case, names, jnp.asarray(indices, dtype=jnp.int32), limit)


def _gauge_index(case, reaches, name, cell):
    if not isinstance(cell, (tuple, list, np.ndarray, jax.Array)):
        raise ValueError(f"Expected a (row, column) pair for gauge: {name}")
    try:
        row, col = cell
        if isinstance(row, (bool, np.bool_)) or isinstance(col, (bool, np.bool_)):
            raise TypeError("Boolean coordinate")
        row, col = integer_index(row), integer_index(col)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Expected integer gauge coordinates: {name}") from error
    rows, cols = case.shape
    if not (1 <= row <= rows and 1 <= col <= cols):
        raise ValueError(f"Gauge outside the grid: {name}")
    return reaches.get(case.slope_index[row - 1, col - 1], -1)


def _input(name, value, *shapes):
    # CPU JAX may share a NumPy buffer even after an equal-dtype cast.
    array = jnp.asarray(value.copy() if isinstance(value, np.ndarray) else value)
    if array.shape not in shapes or array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be real with shape {' or '.join(map(str, shapes))}")
    return array.astype(jnp.float64)
