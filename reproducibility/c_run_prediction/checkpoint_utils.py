"""Durable progress for trusted, local training runs."""
import hashlib
import json
import os
import random
from contextlib import contextmanager
from pathlib import Path

import joblib
import numpy as np


@contextmanager
def atomic_path(destination):
    """Leave the previous checkpoint intact if serialization is interrupted."""
    destination = Path(destination)
    # One writer per experiment directory; reuse a stale temporary after a hard kill.
    temporary = destination.with_name(f".{destination.name}.tmp")
    try:
        yield temporary
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def fingerprint(config, *frames, files=()):
    digest = hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode())
    for path in files:
        path = Path(path)
        stat = path.stat()
        digest.update(f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    for frame in frames:
        digest.update(frame.to_csv(index=False).encode())
    return digest.hexdigest()


def load_progress(path, identity):
    if not path.exists():
        return None
    state = joblib.load(path)
    if state.get("identity") != identity:
        raise ValueError(f"Incompatible resume state: {path}. Remove it to start fresh.")
    return state


def save_progress(path, state):
    with atomic_path(path) as temporary:
        joblib.dump(state, temporary)


def random_state():
    import torch
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_random_state(state):
    import torch
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_image_progress(path, state):
    import torch
    with atomic_path(path) as temporary:
        torch.save(state, temporary)


def load_image_progress(path, identity):
    import torch
    if not path.exists():
        return None
    # These files contain RNG state and are only loaded from this run's trusted output.
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("identity") != identity:
        raise ValueError(f"Incompatible resume state: {path}. Remove it to start fresh.")
    return state
