"""Composable intervals for the CPU, double-precision RRI solver.

Prepare once outside JAX transformations. Only the state crosses time boundaries.
Pass the physical inputs explicitly when continuing or branching a simulation.
See docs/research.md for a first run and docs/research/reference.md for the API.
"""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from operator import index as integer_index
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import solver
from .domain import Case, Initial, load_case, validate_parameters, validate_rain_times

__all__ = ["prepare", "Model", "RunSettings", "Inputs", "State", "Window", "Balance", "Status"]


def _array(name, value, shape):
    # CPU JAX may otherwise retain a caller's writable NumPy buffer.
    x = jnp.asarray(value.copy() if isinstance(value, np.ndarray) else value)
    if x.dtype.kind not in "iuf" or x.shape != shape:
        raise ValueError(f"{name} must be real with shape {shape}")
    return x.astype(jnp.float64)


def _finite(tree):
    return jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(tree)]))


# Multiple reasons may apply. An integer leaf can travel through scan and vmap.
_DEPTH, _TIME, _LIMIT, _MIN_STEP, _NONFINITE, _NEGATIVE = 1, 2, 4, 8, 16, 32
_ROUGHNESS, _CONDUCTIVITY, _RAIN = 64, 128, 256
_MESSAGES = {
    _DEPTH: "invalid input (river_depth)",
    _TIME: "interval outside forcing horizon",
    _LIMIT: "integrator attempt limit",
    _MIN_STEP: "tolerance exceeded at minimum step",
    _NONFINITE: "nonfinite value",
    _NEGATIVE: "negative water storage",
    _ROUGHNESS: "invalid input (slope_n)",
    _CONDUCTIVITY: "invalid input (ksv)",
    _RAIN: "invalid input (rain)",
}


def _flag(test, bit):
    return jnp.where(test, jnp.int32(bit), jnp.int32(0))


def _state_flags(core):
    negative = (jnp.any(core.hs < -1e-12) | jnp.any(core.hr < -1e-12)
                | jnp.any(core.infiltrated < -1e-12))
    return (_flag(core.step_limit_hit, _LIMIT) | _flag(core.min_step_accepts > 0, _MIN_STEP)
            | _flag(~_finite(core), _NONFINITE) | _flag(negative, _NEGATIVE))


class Status(NamedTuple):
    """Trial diagnostics carried through JAX transformations.

    Attributes
    ----------
    code : jax.Array
        Scalar integer per trial. Zero indicates success. Use check() on the
        host to report failure reasons after a transformed computation.
    """

    code: jax.Array

    @property
    def ok(self):
        """Boolean success mask with the same shape as code."""
        return self.code == 0

    def check(self, *values):
        """Check all trials on the host after leaving JAX transformations.

        Parameters
        ----------
        *values : array_like or pytree
            Optional objectives or derivatives to check for finiteness.

        Raises
        ------
        ValueError
            If the batch is empty.
        ArithmeticError
            If any trial failed or a supplied value has a nonfinite leaf entry.
        """
        code = np.asarray(self.code)
        if not code.size:
            raise ValueError("No members to check")
        if np.any(code):
            failures = []
            for index in np.argwhere(code != 0)[:6]:
                flag = int(code[tuple(index)])
                causes = ", ".join(msg for bit, msg in _MESSAGES.items() if flag & bit)
                failures.append(f"{index.tolist()} {causes}" if code.ndim else causes)
            raise ArithmeticError(f"{np.count_nonzero(code)} failure(s): " + " / ".join(failures))
        if not all(np.isfinite(x).all() for x in jax.tree.leaves(values)):
            raise ArithmeticError("Nonfinite objective or derivative")


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class Inputs:
    """Physical inputs available from Model.default_inputs.

    Attributes
    ----------
    slope_n : jax.Array
        Positive Manning roughness (s/m^(1/3)) per active slope cell.
    ksv : jax.Array
        Vertical conductivity (m/s) per active slope cell.
    rain : jax.Array
        Rain rate (m/s) of shape (frames, active slope cells).
    """

    slope_n: jax.Array
    ksv: jax.Array
    rain: jax.Array
    _owner: object = field(metadata={"static": True}, repr=False)

    def replace(self, **changes) -> "Inputs":
        """Return a copy with selected fields replaced.

        Parameters
        ----------
        **changes : array_like
            Supply slope_n, ksv or rain in the original shape and cell order.
            All values must be finite. Roughness must be positive, rain and
            conductivity nonnegative. Preserve the zero locations of ksv.

        Returns
        -------
        Inputs
            Updated inputs. Real arrays are checked for shape and converted
            to float64 here. Model.run reports value errors through its status.
        """
        unknown = set(changes) - {"slope_n", "ksv", "rain"}
        if unknown:
            raise ValueError(f"Unknown input: {', '.join(sorted(unknown))}")
        return replace(self, **{k: _array(k, v, getattr(self, k).shape) for k, v in changes.items()})


def _prepare_inputs(inputs, defaults):
    # A vmapped solve may evaluate invalid trials too. Use safe operands for
    # each field independently. A joint mask would copy a shared storm once
    # per roughness vector. Rejected results never advance the clock.
    for name in ("slope_n", "ksv", "rain"):
        value = getattr(inputs, name)
        if value.shape != getattr(defaults, name).shape or value.dtype != jnp.float64:
            raise ValueError(f"Unexpected {name} shape or dtype")
    n, k, rain = inputs.slope_n, inputs.ksv, inputs.rain
    n_ok = jnp.all(jnp.isfinite(n) & (n > 0))
    k_ok = jnp.all(jnp.isfinite(k) & (k >= 0) & ((k > 0) == (defaults.ksv > 0)))
    rain_ok = jnp.all(jnp.isfinite(rain) & (rain >= 0))
    safe = replace(inputs, slope_n=jnp.where(n_ok, n, defaults.slope_n),
                   ksv=jnp.where(k_ok, k, defaults.ksv), rain=jnp.where(rain_ok, rain, 0.0))
    return safe, _flag(~n_ok, _ROUGHNESS) | _flag(~k_ok, _CONDUCTIVITY) | _flag(~rain_ok, _RAIN)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class State:
    """Simulation boundary returned by Model.start or a subsequent operation.

    Attributes
    ----------
    step : jax.Array
        Scalar count of completed outer steps since the case began.
    status : Status
        Cumulative trial status. Failures persist across period boundaries.
    adjustment_volume : jax.Array
        Net external water added by depth adjustments this period (m³).
    """

    step: jax.Array
    status: Status
    adjustment_volume: jax.Array
    _core: solver.State = field(repr=False)
    _owner: object = field(metadata={"static": True}, repr=False)

    @property
    def river_depth(self):
        """Depth above the bed (m) in river-cell order."""
        return self._core.hr

    @property
    def slope_depth(self):
        """Equivalent water depth (m) in active slope-cell order."""
        return self._core.hs

    @property
    def infiltrated(self):
        """Accumulated infiltration depth (m) in active slope-cell order."""
        return self._core.infiltrated

    @property
    def max_river_attempts(self):
        """Peak river attempts in one outer step this period, including retries.

        Zero before the first step or when the domain has no river cells.
        Failed intervals retain the starting value.
        """
        return self._core.max_river_attempts

    @property
    def max_slope_attempts(self):
        """Peak slope attempts in one outer step this period, including retries.

        Zero before the first step. Failed intervals retain the starting value.
        """
        return self._core.max_slope_attempts

    @property
    def storage_reference(self):
        """Opening storage plus signed adjustments for this period (m³)."""
        return self._core.initial_storage

    def check(self, *values):
        """Call Status.check on the host for this state and any supplied values."""
        self.status.check(*values)


def _commit(previous, proposed):
    """Keep the starting boundary on failure, including the new failure reasons."""
    chosen = jax.tree.map(lambda y, x: jnp.where(proposed.status.ok, y, x), proposed, previous)
    return replace(chosen, status=proposed.status)


class Balance(NamedTuple):
    """Volume series (m³) of shape (steps,) at outer-step ends.

    Rain and outflow accumulate from the period start. Storage comprises
    slope, river and infiltration volumes. Accumulated infiltration includes
    the initial value and survives new_period. The residual is storage_reference
    plus rain minus outflow minus storage.
    """

    rain: jax.Array
    outflow: jax.Array
    storage: jax.Array
    residual: jax.Array
    slope: jax.Array
    river: jax.Array
    infiltration: jax.Array


class Window(NamedTuple):
    """Interval result from Model.run.

    Attributes
    ----------
    end : State
        Boundary to pass to the next interval.
    time_seconds : jax.Array
        Step ends in seconds from case start, shape (steps,).
    discharge : jax.Array
        Step means (m³/s), shape (steps, gauges) in Model.gauge_names order.
        RRI uses different integration weights for flow reporting and storage.
    gauge_depth : jax.Array
        Step-end depths (m) in the same shape and order as discharge.
    balance : Balance
        Period water accounting at each step end.
    """

    end: State
    time_seconds: jax.Array
    discharge: jax.Array
    gauge_depth: jax.Array
    balance: Balance

    @property
    def status(self):
        """Trial status at the end of the interval."""
        return self.end.status

    def check(self, *values):
        """Call Status.check on the host for this window and any supplied values."""
        self.status.check(*values)


@dataclass(frozen=True)
class RunSettings:
    """Static integration settings available from Model.settings.

    Attributes
    ----------
    river_dt : int
        Positive initial river trial duration (s), capped by the outer step.
    limit : int
        Positive attempt budget per adaptive integration, including retries.
        Normally leave this at its default. State.max_river_attempts and
        State.max_slope_attempts report usage in successful runs.
    enable_reverse : bool
        Use checkpointed blocks for reverse-mode differentiation. Defaults
        to False for ordinary runs and forward-mode differentiation.
    """

    river_dt: int
    limit: int
    enable_reverse: bool = False

    def __post_init__(self):
        if type(self.river_dt) is not int or self.river_dt <= 0:
            raise ValueError("river_dt must be a positive static integer in seconds")
        if type(self.limit) is not int or self.limit <= 0:
            raise ValueError("limit must be a positive integer")
        if type(self.enable_reverse) is not bool:
            raise ValueError("enable_reverse must be a static boolean")


@dataclass(frozen=True, eq=False)
class Model:
    """Domain returned by prepare. Capture it in a closure for JAX transformations.

    Attributes
    ----------
    gauge_names : tuple of str
        Names in output column order.
    default_inputs : Inputs
        Case parameters and rain for the full forcing horizon.
    settings : RunSettings
        Static integration options for this model.
    """

    _case: Case = field(repr=False)
    gauge_names: tuple[str, ...]
    _gauges: jax.Array = field(repr=False)
    default_inputs: Inputs = field(repr=False)
    settings: RunSettings

    def with_settings(self, **changes) -> "Model":
        """Configure integration outside JAX transformations.

        Parameters
        ----------
        **changes
            RunSettings fields to override. Set enable_reverse=True before
            using reverse-mode differentiation through run.

        Returns
        -------
        Model
            A model sharing the original clock, states and inputs.

        Raises
        ------
        TypeError
            If a setting name is unknown.
        ValueError
            If a setting has an invalid type or value.
        """
        return replace(self, settings=replace(self.settings, **changes))

    @property
    def steps(self):
        """Number of outer steps in the forcing horizon."""
        return self._case.steps

    @property
    def dt(self):
        """Outer step duration in seconds."""
        return self._case.dt

    @property
    def initial_river_depth(self):
        """Default initial depth (m), in river-cell order."""
        return jnp.asarray(self._case.initial.river)

    @property
    def rain_times(self):
        """Rain frame times (seconds from the start of the case)."""
        return jnp.asarray(self._case.forcing.times)

    @property
    def grid_shape(self):
        """Grid dimensions as (rows, columns)."""
        return self._case.shape

    @property
    def slope_outlet(self):
        """Boolean mask of outlets in active slope-cell order."""
        return jnp.asarray(self._case.graph.slope_outlet)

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
    def gauge_cells(self):
        """One-based (row, column) pairs in discharge and gauge_depth column order."""
        return self.river_cells[self._gauges]

    @property
    def river_storage_area(self):
        """Effective storage area (m²) in river order."""
        return jnp.asarray(solver.river_storage_area(self._case.graph))

    @property
    def river_outlet(self):
        """Boolean mask of outlets in river order."""
        return jnp.asarray(self._case.graph.river_outlet)

    def _check_state(self, state):
        if not isinstance(state, State) or state._owner is not self.default_inputs._owner:
            raise ValueError("Expected a State from this model, not a different prepared domain")
        if not isinstance(state.step, jax.Array) or state.step.shape != () or state.step.dtype != jnp.int32:
            raise ValueError("Expected a scalar int32 step in State")
        return state.status.code | _flag((state.step < 0) | (state.step > self.steps), _TIME)

    def _depth(self, value, step):
        h = _array("river_depth", value, self._case.initial.river.shape)
        ok = (jnp.all(jnp.isfinite(h) & (h >= 0))
              & ((step == 0) | jnp.all(~self.river_outlet | (h == 0))))
        return h, _flag(~ok, _DEPTH)

    def _begin(self, step, initial, code):
        core = solver.initial_state(self._case.graph, jax.tree.map(jnp.asarray, initial))
        return State(step, Status(code | _state_flags(core)), jnp.float64(0), core,
                     self.default_inputs._owner)

    def start(self, *, river_depth=None) -> State:
        """Initialize the first period at step zero.

        Parameters
        ----------
        river_depth : array_like, optional
            Finite nonnegative depths (m), one per river cell including
            outlets, in river_cells order. Defaults to initial_river_depth.

        Returns
        -------
        State
            Opening boundary. Invalid depth values flag the state and
            select the case depths. Check the result on the host.
        """
        initial = self._case.initial
        code = jnp.int32(0)
        if river_depth is not None:
            h, code = self._depth(river_depth, 0)
            initial = initial._replace(river=jnp.where(code == 0, h, initial.river))
        return self._begin(jnp.int32(0), initial, code)

    def new_period(self, state: State) -> State:
        """Begin a new accounting period at the current boundary.

        Parameters
        ----------
        state : State
            Boundary from this prepared domain.

        Returns
        -------
        State
            On success, the same time, depths and accumulated infiltration
            with reset totals and extrema, including both attempt maxima.
            Current storage becomes the new reference. Existing failures persist.
        """
        code = self._check_state(state)
        initial = Initial(state.slope_depth, state.river_depth, state.infiltrated)
        return _commit(state, self._begin(state.step, initial, code))

    def adjust_river_depth(self, state: State, *, river_depth) -> tuple[State, jax.Array]:
        """Replace river depths without advancing time.

        Parameters
        ----------
        state : State
            Boundary from this prepared domain.
        river_depth : array_like
            Finite nonnegative depths (m) in river_cells order, shape
            (river cells,). Outlet depths must be zero after step zero.

        Returns
        -------
        State
            Updated boundary with the signed change added to adjustment_volume
            and storage_reference. On failure, the old boundary carries the
            failure status.
        jax.Array
            Scalar volume change (m³) from the depth increments across all
            reaches. Positive for additions, NaN on failure.
        """
        code = self._check_state(state)
        h, invalid = self._depth(river_depth, state.step)
        graph = self._case.graph
        volume = solver.river_volume(h, graph)
        # Rectangular reaches have fixed area. Subtract depths first so that
        # rounding two large volumes cannot erase a small signed correction.
        delta = jnp.sum(solver.river_volume(h - state.river_depth, graph))
        total = state.adjustment_volume + delta
        reference = state.storage_reference + delta
        code |= invalid | _flag(~_finite((jnp.sum(volume), reference, total)), _NONFINITE)
        core = state._core._replace(hr=h, initial_storage=reference)
        changed = replace(state, status=Status(code), adjustment_volume=total, _core=core)
        return _commit(state, changed), jnp.where(changed.status.ok, delta, jnp.nan)

    def run(self, state: State, inputs: Inputs, *, steps: int) -> Window:
        """Advance one interval using explicit physical inputs.

        Parameters
        ----------
        state : State
            Starting boundary from this prepared domain.
        inputs : Inputs
            Full-horizon inputs from this domain, even for a short interval.
        steps : int
            Positive static Python integer. The interval must end within
            the forcing horizon.

        Returns
        -------
        Window
            End state and series for the requested steps. On failure the
            starting boundary carries the failure status, times are -1 and
            observations and balance are NaN.

        Raises
        ------
        ValueError
            If state or inputs belong to another domain, a checked shape or
            dtype is invalid, or steps is outside 1..model.steps. Exceeding
            the remaining time from state.step instead flags the window.

        Notes
        -----
        Check the returned status on the host after JAX transformations,
        before using results. For reverse mode, capture a model configured
        with enable_reverse=True and return status as auxiliary data alongside
        the objective. No preliminary run is required to size the blocks.
        """
        code = self._check_state(state)
        if not isinstance(inputs, Inputs) or inputs._owner is not self.default_inputs._owner:
            raise ValueError("Expected Inputs from this model, not a different prepared domain")
        if type(steps) is not int or not 1 <= steps <= self.steps:
            raise ValueError("steps must be a positive static integer within the horizon")
        u, invalid = _prepare_inputs(inputs, self.default_inputs)
        code |= invalid | _flag(state.step > self.steps - steps, _TIME)
        valid = code == 0
        indices = jnp.where(valid, state.step, jnp.int32(0)) + jnp.arange(steps, dtype=jnp.int32)
        case = self._case
        settings = solver.Settings(case.dt, self.settings.river_dt, limit=self.settings.limit,
                                   adjoint=self.settings.enable_reverse)
        params = case.params._replace(slope_n=u.slope_n, ksv=u.ksv)
        forcing = case.forcing._replace(rain=u.rain)
        core, obs = solver.trajectory(state._core, indices, case.graph, params, forcing,
                                      self._gauges, settings)
        flags = _state_flags(core) | _flag(~_finite(obs), _NONFINITE)
        status = Status(jnp.where(valid, flags, code))
        end = _commit(state, replace(state, step=state.step + steps, status=status, _core=core))
        seconds = (indices.astype(jnp.int64) + 1) * case.dt
        q, h, water = jax.tree.map(lambda a: jnp.where(status.ok, a, jnp.nan), obs)
        return Window(end, jnp.where(status.ok, seconds, -1), q, h, Balance(*water.T))


def prepare(source, *, gauges=None, limit=solver.Settings.limit) -> Model:
    """Prepare a model on the host before applying JAX transformations.

    Parameters
    ----------
    source : str, path-like or Case
        Control file path or loaded case. The model takes a private copy
        of a supplied case.
    gauges : str, sequence of str, mapping or None, optional
        Select case names in order (default all), or map names to one-based
        (row, column) pairs. Use distinct interior river cells. New names
        are allowed at explicit locations. Existing names cannot move.
        Pass gauges=() for zero output columns.
    limit : int, optional
        Positive attempt budget per adaptive integration, including retries.
        Defaults to 7000.

    Returns
    -------
    Model
        Prepared domain with default inputs and ordered gauges.

    Raises
    ------
    RuntimeError
        If the default JAX backend is not CPU or float64 is disabled.
    ValueError
        If a gauge selection, attempt limit or case validation fails.

    Notes
    -----
    Set JAX_PLATFORMS=cpu and JAX_ENABLE_X64=1 before starting Python.
    Paths in a control file are relative to its parent directory and may
    point outside it. Only use trusted input files.
    """
    if not jax.config.jax_enable_x64 or jax.default_backend() != "cpu":
        raise RuntimeError("Research runs require CPU and float64. Set JAX_PLATFORMS=cpu "
                           "and JAX_ENABLE_X64=1 before starting Python.")
    if isinstance(source, Case):
        # A later mutation of the caller's Case must not change a state or JIT closure.
        case = _copy_case(source)
    else:
        path = Path(source).absolute()
        # Use the same path resolution as "rri run", including shared input directories.
        case = load_case(path.parent, input_file=path, allow_external=True)
    settings = RunSettings(case.river_dt, limit)
    names, indices = _select_gauges(case, gauges)
    inputs = Inputs(jnp.asarray(case.params.slope_n), jnp.asarray(case.params.ksv),
                    jnp.asarray(case.forcing.rain), object())
    return Model(case, names, jnp.asarray(indices, dtype=jnp.int32), inputs, settings)


def _copy_case(source):
    """Validate a private copy of the editable inputs from a loaded Case."""
    case = deepcopy(source)
    if type(case.dt) is not int or case.dt <= 0 or type(case.steps) is not int or case.steps <= 0:
        raise ValueError("Expected positive integer dt and steps")
    cells, rivers = case.graph.elevation.size, case.graph.river_cell.size

    def real_array(name, values, shape):
        a = np.asarray(values)
        if a.shape != shape or a.dtype.kind not in "iuf":
            raise ValueError(f"Expected real {name} with shape {shape}")
        return a.astype(np.float64, copy=False)

    # Check every shape before comparing fields, to avoid accidental broadcasting.
    case.params = case.params._replace(**{
        name: real_array(name, values, (rivers if name == "river_n" else cells,))
        for name, values in case.params._asdict().items()
    })
    validate_parameters(case.params)
    depths = {}
    for name, values in case.initial._asdict().items():
        depth = real_array(name, values, (rivers if name == "river" else cells,))
        if not np.isfinite(depth).all() or np.any(depth < 0):
            raise ValueError(f"Expected nonnegative finite initial {name}")
        depths[name] = depth
    case.initial = Initial(**depths)
    times = np.asarray(case.forcing.times)
    validate_rain_times(times, case.steps * case.dt)
    rain = real_array("rain for each frame", case.forcing.rain, (len(times), cells))
    if not np.isfinite(rain).all() or np.any(rain < 0):
        raise ValueError("Expected nonnegative finite rain for each frame and active cell")
    case.forcing = case.forcing._replace(times=times, rain=rain)
    return case


def _select_gauges(case, gauges):
    if isinstance(gauges, tuple) and not gauges:
        return (), []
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
        else:
            index = known
        if index in indices:
            raise ValueError(f"Duplicate gauge location: {name}")
        if not 0 <= index < len(case.graph.river_cell) or case.graph.river_outlet[index]:
            raise ValueError(f"Expected an interior river gauge: {name}")
        indices.append(index)
    return names, indices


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
