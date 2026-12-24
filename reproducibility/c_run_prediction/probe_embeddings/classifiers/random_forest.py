"""Random-forest probe for unscaled embedding features."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier

from .base import ProbeDefinition


def search_space(_train_size: int) -> list[dict]:
    return [
        {"max_features": max_features, "min_samples_leaf": min_samples_leaf}
        for max_features in ("sqrt", 0.25)
        for min_samples_leaf in (1, 2, 5)
    ]


def build_model(parameters: dict, seed: int, workers: int):
    return RandomForestClassifier(
        n_estimators=200,
        max_features=parameters["max_features"],
        min_samples_leaf=parameters["min_samples_leaf"],
        max_leaf_nodes=4096,
        bootstrap=True,
        class_weight=None,
        n_jobs=workers,
        random_state=seed,
    )


DEFINITION = ProbeDefinition(
    name="random_forest",
    display_name="Random forest",
    description=(
        "200-tree random forest capped at 4,096 leaves on unscaled embeddings"
    ),
    search=search_space,
    build=build_model,
)
