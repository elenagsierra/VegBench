"""Fixed cosine 1-nearest-neighbor ablation."""

from __future__ import annotations

from .base import ProbeDefinition
from .knn import build_model


def search_space(train_size: int) -> list[dict]:
    return [{"n_neighbors": 1, "weights": "uniform"}] if train_size >= 1 else []


DEFINITION = ProbeDefinition(
    name="nearest_neighbors",
    display_name="1-NN",
    description="L2 normalization + fixed brute-force cosine 1-NN",
    search=search_space,
    build=build_model,
)
