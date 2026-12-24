"""Registry of probing methods."""

from __future__ import annotations

from .base import ProbeDefinition
from .knn import DEFINITION as KNN
from .lightgbm import DEFINITION as LIGHTGBM
from .linear import DEFINITION as LINEAR
from .mlp import DEFINITION as MLP
from .nearest_neighbors import DEFINITION as NEAREST_NEIGHBORS
from .random_forest import DEFINITION as RANDOM_FOREST


PROBES: dict[str, ProbeDefinition] = {
    definition.name: definition
    for definition in (LINEAR, MLP, RANDOM_FOREST, KNN, NEAREST_NEIGHBORS, LIGHTGBM)
}

FIXED_HYPERPARAMETERS: dict[str, dict[str, object]] = {
    "linear": {"C": 0.01},
    "mlp": {"hidden_units": 256, "alpha": 0.001},
    "random_forest": {"max_features": 0.25, "min_samples_leaf": 2},
    "knn": {"n_neighbors": 10, "weights": "distance"},
    "nearest_neighbors": {"n_neighbors": 1, "weights": "uniform"},
    "lightgbm": {"num_leaves": 31, "min_child_samples": 20},
}


def get_probe(name: str) -> ProbeDefinition:
    try:
        return PROBES[name]
    except KeyError as error:
        raise ValueError(
            f"Unknown probe {name!r}; available probes: {', '.join(PROBES)}"
        ) from error


def hyperparameter_candidates(
    name: str, train_size: int, fix_hyperparameters: bool
) -> list[dict]:
    """Return either the full search grid or one benchmark-derived setting."""
    definition = get_probe(name)
    if fix_hyperparameters:
        parameters = FIXED_HYPERPARAMETERS[name].copy()
        if parameters not in definition.search(train_size):
            raise ValueError(
                f"Fixed hyperparameters for {name!r} are invalid with "
                f"{train_size} training rows: {parameters}"
            )
        return [parameters]
    return definition.search(train_size)


__all__ = [
    "FIXED_HYPERPARAMETERS",
    "PROBES",
    "ProbeDefinition",
    "get_probe",
    "hyperparameter_candidates",
]
