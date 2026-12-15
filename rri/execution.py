"""Shared execution for direct RRI output and recorded verification runs."""

from pathlib import Path

import jax.numpy as jnp
import numpy as np

from .domain import load_case
from .output_formats import OutputPlan
from .solver import Observation, Settings
from .solver import initial_state, snapshot_step, trajectory


DIRECT_OUTPUT_BATCH_STEPS = 256


def check_state(state):
    if bool(state.step_limit_hit):
        failed_step = int(state.river_accuracy_step)
        if failed_step:
            _, dt, depth, flux, attempts = np.asarray(state.river_accuracy)
            raise ArithmeticError(
                f"River accuracy not met at the minimum step (external step {failed_step}, dt={dt:.9g} s, "
                f"depth error ratio={depth:.6g}, flux error ratio={flux:.6g}, attempts={int(attempts)})"
            )
        raise ArithmeticError(
            f"Integrator exhausted attempts (river={state.max_river_attempts}, slope={state.max_slope_attempts})"
        )
    if not all(np.isfinite(field).all() for field in state):
        raise ArithmeticError("JAX produced nonfinite state")
    if min(np.min(state.hs, initial=0), np.min(state.hr, initial=0),
           np.min(state.infiltrated, initial=0)) < -1e-12:
        raise ArithmeticError("Negative storage in JAX state")



class DirectInputError(ValueError):
    """Invalid input or output supplied to the direct-run command."""


def run_input(input_file, *, overwrite=True):
    """Run a control file in place, writing only configured RRI outputs."""
    input_file = Path(input_file).absolute()
    inputs = set()
    try:
        case = load_case(input_file.parent, input_file=input_file, allow_external=True, input_files=inputs)
        output = OutputPlan(input_file, case, inputs, overwrite=overwrite)
    except (OSError, ValueError) as error:
        raise DirectInputError(str(error)) from error
    print(f"JAX input: {input_file}", flush=True)
    simulate_case(case, Settings(case.dt, case.river_dt), output_plan=output)


def solve_small(case, settings, params=None):
    state = initial_state(case.graph, case.initial)
    return trajectory(state, jnp.arange(case.steps, dtype=jnp.int32), case.graph,
                      case.params if params is None else params, case.forcing, case.gauge_river, settings)



def simulate_case(case, settings, *, output_plan=None, recorder=None):
    """Advance the shared model, optionally writing RRI output or verification records."""
    state = initial_state(case.graph, case.initial)
    next_step = 0
    snapshot_count = 0
    if recorder is not None:
        state, next_step, snapshot_count = recorder.start(case, state)
        check_state(state)
    args = (case.graph, case.params, case.forcing, case.gauge_river, settings)
    active = case.slope_index >= 0
    river_cells = np.flatnonzero(active)[case.graph.river_cell]

    def retain(current, observed, steps):
        failed_step = int(current.river_accuracy_step) if settings.river_flux_rtol is not None else 0
        completed = steps if not failed_step else steps[steps < failed_step]
        count = len(completed)
        times = completed * case.dt
        on_hour = times % 3600 == 0
        batch = Observation(np.atleast_2d(observed.discharge)[:count][on_hour],
                            np.atleast_2d(observed.stage)[:count][on_hour],
                            np.atleast_2d(observed.storage)[:count])
        if recorder is not None:
            recorder.retain(current, batch, failed_step)
        check_state(current)
        if output_plan is not None:
            output_plan.append_series(case, batch, times[on_hour])

    def advance_to(end):
        nonlocal state, next_step
        batch_size = DIRECT_OUTPUT_BATCH_STEPS if output_plan is not None else end - next_step
        while next_step < end:
            stop = min(end, next_step + batch_size)
            steps = np.arange(next_step, stop, dtype=np.int32)
            state, observed = trajectory(state, steps, *args)
            retain(state, observed, steps + 1)
            next_step = stop

    if output_plan is not None:
        output_plan.start_series(case)
    for index, end in enumerate(case.snapshots[snapshot_count:].tolist(), start=snapshot_count + 1):
        advance_to(end - 1)
        collect_flux = output_plan is not None and any(output_plan.flags[4:6])
        result = snapshot_step(state, jnp.int32(end - 1), *args, observe_slope=collect_flux,
                               observation_graph=output_plan.observation_graph if collect_flux else None)
        state, observed, qr = result[:3]
        retain(state, observed, np.array([end]))
        next_step = end
        hs = np.full(case.shape, -0.1)
        hs[active] = np.asarray(state.hs)
        hr = np.where(active, 0.0, -0.1)
        discharge = hr.copy()
        hr.flat[river_cells] = np.asarray(state.hr)
        discharge.flat[river_cells] = np.asarray(qr)
        if output_plan is not None:
            output_plan.snapshot(case, index, state, hs, hr, discharge, np.asarray(result[3]) if collect_flux else None)
        if recorder is not None:
            recorder.snapshot(index, end, state, hs, hr, discharge)
        if index == 1 or index == len(case.snapshots) or index % 12 == 0:
            print(f"Snapshots {index}/{len(case.snapshots)}, integration step {end}/{case.steps}", flush=True)

    advance_to(case.steps)
    check_state(state)
    return recorder.finish(state, active) if recorder is not None else None
