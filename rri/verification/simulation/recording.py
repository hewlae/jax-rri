"""Recorded verification runs, checkpoints, and their saved output histories."""

from pathlib import Path
import shutil

import jax.numpy as jnp
import numpy as np

from ...casefiles import write_json
from ...checkpoint import load_checkpoint, save_checkpoint, save_npz
from ...execution import simulate_case as execute
from ...solver import RIVER_ACCURACY_FIELDS, STORAGE_FIELDS, Observation


class VerificationRecorder:
    def __init__(self, run, signature, resume=None):
        self.run = Path(run)
        self.signature = signature
        self.resume = resume
        self.storage, self.discharge, self.stage = [], [], []

    def start(self, case, state):
        self.case = case
        steps = np.arange(1, case.steps + 1)
        self.hourly = steps[(steps * case.dt) % 3600 == 0] * case.dt
        self.gauges = len(case.gauge_names)
        next_step = snapshot_count = 0
        if self.resume is not None:
            next_step, state, history = load_checkpoint(self.resume, state, self.signature)
            if not isinstance(next_step, int) or not 0 <= next_step <= case.steps:
                raise ValueError(f"Checkpoint is outside the output schedule: {self.resume}")
            expected_hourly = np.count_nonzero(self.hourly <= next_step * case.dt)
            if (history.storage.shape != (next_step, len(STORAGE_FIELDS))
                    or history.discharge.shape != (expected_hourly, self.gauges)
                    or history.stage.shape != history.discharge.shape):
                raise ValueError(f"Checkpoint output prefix disagrees with its step: {self.resume}")
            self.storage.extend(history.storage)
            self.discharge.extend(history.discharge)
            self.stage.extend(history.stage)
            snapshot_count = int(np.searchsorted(case.snapshots, next_step, side="right"))
            for index, step in enumerate(case.snapshots[:snapshot_count], start=1):
                name = f"snapshot-{index:06d}.npz"
                source = self.resume.parent / name
                with np.load(source, allow_pickle=False) as snapshot:
                    if int(snapshot["step"]) != step:
                        raise ValueError(f"Invalid snapshot in checkpoint output prefix: {source}")
                shutil.copyfile(source, self.run / name)
        return state, next_step, snapshot_count

    def collected(self):
        return Observation(np.asarray(self.discharge).reshape(len(self.discharge), self.gauges),
                           np.asarray(self.stage).reshape(len(self.stage), self.gauges),
                           np.asarray(self.storage).reshape(len(self.storage), len(STORAGE_FIELDS)))

    def retain(self, current, batch, failed_step):
        self.storage.extend(batch.storage)
        self.discharge.extend(batch.discharge)
        self.stage.extend(batch.stage)
        if failed_step:
            last_completed = failed_step - 1
            checkpoint = self.run / f"checkpoint-{last_completed:06d}.npz"
            valid_state = current._replace(step_limit_hit=jnp.bool_(False), river_accuracy_step=jnp.int32(0),
                                           river_accuracy=jnp.zeros_like(current.river_accuracy))
            if not checkpoint.exists():
                save_checkpoint(checkpoint, last_completed, valid_state, self.collected(), self.signature)
            accuracy = {
                name: float(value) if np.isfinite(value) else str(value)
                for name, value in zip(RIVER_ACCURACY_FIELDS, np.asarray(current.river_accuracy), strict=True)
            }
            accuracy["river_attempts"] = int(accuracy["river_attempts"])
            write_json(self.run / "failure.json", {
                "reason": "river_accuracy_at_minimum_step", "external_step": failed_step,
                "interval_start_s": last_completed * self.case.dt, "last_completed_step": last_completed,
                "last_completed_checkpoint": checkpoint.name, **accuracy,
            })

    def snapshot(self, index, step, state, hs, hr, discharge):
        save_npz(self.run / f"snapshot-{index:06d}.npz", step=step, hs=hs, hr=hr, qr=discharge)
        save_checkpoint(self.run / f"checkpoint-{step:06d}.npz", step, state, self.collected(), self.signature)

    def finish(self, state, active):
        case = self.case
        history = self.collected()
        checkpoint = self.run / f"checkpoint-{case.steps:06d}.npz"
        if not checkpoint.exists():
            save_checkpoint(checkpoint, case.steps, state, history, self.signature)
        max_hs = np.full(case.shape, -0.1)
        max_hs[active] = np.asarray(state.max_hs)
        save_npz(self.run / "series.npz", time_seconds=self.hourly, discharge=history.discharge, stage=history.stage,
                 gauge_names=case.gauge_names, storage=history.storage, storage_fields=STORAGE_FIELDS,
                 max_hs=max_hs, active=active)
        return {
            "cells": int(case.graph.elevation.size), "river_cells": int(case.graph.river_cell.size),
            "initial_storage_m3": float(state.initial_storage), "rain_m3": float(state.rain), "outlet_m3": float(state.out),
            "max_balance_error_m3": float(state.max_balance_error),
            "max_balance_error_fraction": float(state.max_balance_error / jnp.maximum(1, state.rain + state.initial_storage)),
            "max_river_attempts": int(state.max_river_attempts), "max_slope_attempts": int(state.max_slope_attempts),
            "min_step_over_tolerance": int(state.min_step_accepts),
            "max_hs_m": float(np.max(max_hs)), "nonnegative_and_finite": True,
        }


def simulate_case(case, settings, run, signature, *, resume=None):
    recorder = VerificationRecorder(run, signature, resume=resume)
    return execute(case, settings, recorder=recorder)
