"""Store exact forward state and the output prefix needed to resume a run."""

from pathlib import Path
import tempfile

import numpy as np

from .solver import Observation, State


FORMAT_VERSION = 3


def save_npz(path, **arrays):
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".save-") as temporary:
        staged = Path(temporary) / path.name
        np.savez_compressed(staged, **arrays)
        staged.replace(path)


def save_checkpoint(path, step, state, history, signature):
    save_npz(
        path, version=np.int64(FORMAT_VERSION), step=np.int64(step), signature=np.str_(signature),
        **{f"state_{name}": np.asarray(value) for name, value in state._asdict().items()},
        **history._asdict(),
    )


def load_checkpoint(path, template, signature):
    with np.load(path, allow_pickle=False) as source:
        if source["version"].item() != FORMAT_VERSION:
            raise ValueError(f"Expected checkpoint format {FORMAT_VERSION} with state_hr (m). "
                             f"Continue older checkpoints with their archived run source: {path}")
        if source["signature"].item() != signature:
            raise ValueError(f"Checkpoint input, settings, source, or runtime differs: {path}")
        step = source["step"].item()
        state = State(*(source[f"state_{name}"] for name in State._fields))
        history = Observation(*(source[name] for name in Observation._fields))
    for name, value, expected in zip(State._fields, state, template, strict=True):
        if value.shape != expected.shape or value.dtype != expected.dtype:
            raise ValueError(f"Invalid checkpoint state field {name}: {path}")
    return step, state, history
