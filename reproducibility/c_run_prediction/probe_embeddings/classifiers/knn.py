"""Cosine k-nearest-neighbors probe."""

from __future__ import annotations

from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

from .base import ProbeDefinition


def search_space(train_size: int) -> list[dict]:
    neighbors = [value for value in (1, 3, 5, 10, 20) if value <= train_size]
    return [
        {"n_neighbors": n_neighbors, "weights": weights}
        for n_neighbors in neighbors
        for weights in ("uniform", "distance")
    ]


def build_model(parameters: dict, seed: int, workers: int):
    del seed
    return make_pipeline(
        Normalizer(norm="l2"),
        KNeighborsClassifier(
            n_neighbors=parameters["n_neighbors"],
            weights=parameters["weights"],
            algorithm="brute",
            metric="cosine",
            n_jobs=workers,
        ),
    )


DEFINITION = ProbeDefinition(
    name="knn",
    display_name="kNN",
    description="L2 normalization + brute-force cosine kNN",
    search=search_space,
    build=build_model,
)
