"""Differentiable gauge series on contiguous windows of a prepared RRI case."""

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .domain import Case, load_case
from .execution import check_state
from .runtime import configure_jax
from .solver import Settings, State, initial_state, trajectory

__all__ = ["prepare", "Model", "Restart", "Window"]


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Restart:
    """Full solver state and inputs for the next step of the same model."""

    state: State
    slope_factor: jax.Array
    rain: jax.Array
    ok: jax.Array
    next_step: int = field(metadata={"static": True})
    _model: "Model" = field(metadata={"static": True}, repr=False)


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
        """After JAX transformations, reject failed runs and nonfinite loss or gradients."""
        check_state(self.end.state)
        if self.end.state.min_step_accepts:
            raise ArithmeticError("Minimum step accepted above tolerance")
        if not self.end.ok:
            raise ArithmeticError("Invalid research inputs or nonfinite simulation results")
        if not all(np.isfinite(x).all() for x in jax.tree.leaves(values)):
            raise ArithmeticError("Nonfinite objective or derivative")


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

    def start(self, *, slope_factor=1.0, river_depth=None, rain=None) -> Restart:
        """Initialize from a scalar roughness multiplier and optional replacement arrays."""
        case = self._case
        factor = _input("slope_factor", slope_factor, ())
        depth = self.river_depth if river_depth is None else _input(
            "river_depth", river_depth, case.initial.river.shape)
        rates = self.rain if rain is None else _input("rain", rain, case.forcing.rain.shape)
        valid = (jnp.isfinite(factor) & (factor > 0)
                 & jnp.all(jnp.isfinite(depth) & (depth >= 0))
                 & jnp.all(jnp.isfinite(rates) & (rates >= 0)))
        # Keep mutable host arrays private, including when start() runs outside jit.
        initial = jax.tree.map(jnp.asarray, case.initial._replace(river=depth))
        state = initial_state(case.graph, initial)
        return Restart(state, factor, rates, valid, 0, self)

    def run(self, start: Restart, stop: int, *, adjoint=False) -> Window:
        """Run [start.next_step, stop). Keep stop and adjoint static under JIT."""
        if start._model is not self:
            raise ValueError("Restart belongs to a different prepared model")
        first = start.next_step
        if type(first) is not int or type(stop) is not int or not 0 <= first < stop <= self.steps:
            raise ValueError("Expected static integer steps 0 <= next_step < stop <= model.steps")
        if type(adjoint) is not bool:
            raise ValueError("adjoint must be a static boolean")
        case = self._case
        params = case.params._replace(slope_n=case.params.slope_n * start.slope_factor)
        forcing = case.forcing._replace(rain=start.rain)
        settings = Settings(case.dt, case.river_dt, limit=self._limit, adjoint=adjoint)
        steps = jnp.arange(first, stop, dtype=jnp.int32)
        state, obs = trajectory(start.state, steps, case.graph, params, forcing, self._gauges, settings)
        ok = start.ok & ~state.step_limit_hit & (state.min_step_accepts == 0)
        for array in (*state, *obs):
            ok &= jnp.all(jnp.isfinite(array))
        for depth in (state.hs, state.hr, state.infiltrated):
            ok &= jnp.all(depth >= -1e-12)
        end = Restart(state, start.slope_factor, start.rain, ok, stop, self)
        times = (steps.astype(jnp.int64) + 1) * case.dt
        return Window(end, times, *(jnp.where(ok, array, jnp.nan) for array in obs))


def prepare(source, *, gauges=None, limit=Settings.limit) -> Model:
    """Load a control file or use a loaded Case. Select river gauges in requested order."""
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
    if not names or len(set(names)) != len(names):
        raise ValueError("Expected nonempty, distinct gauge names")
    indices = []
    for name in names:
        if case.gauge_names.count(name) != 1:
            raise ValueError(f"Unknown or ambiguous gauge: {name}")
        index = case.gauge_river[case.gauge_names.index(name)]
        if not 0 <= index < len(case.graph.river_cell) or case.graph.river_outlet[index]:
            raise ValueError(f"Expected an interior river gauge: {name}")
        indices.append(index)
    return Model(case, names, jnp.asarray(indices, dtype=jnp.int32), limit)


def _input(name, value, shape):
    array = jnp.asarray(value)
    if array.shape != shape or array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be real with shape {shape}")
    return array.astype(jnp.float64)
