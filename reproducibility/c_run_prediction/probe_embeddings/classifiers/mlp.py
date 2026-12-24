"""One-hidden-layer ReLU MLP probe."""

from __future__ import annotations

from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .base import ProbeDefinition


def search_space(_train_size: int) -> list[dict]:
    return [
        {"hidden_units": hidden_units, "alpha": alpha}
        for hidden_units in (128, 256)
        for alpha in (1e-5, 1e-4, 1e-3)
    ]


def classifier(parameters: dict, seed: int) -> MLPClassifier:
    return MLPClassifier(
        hidden_layer_sizes=(parameters["hidden_units"],),
        activation="relu",
        solver="adam",
        alpha=parameters["alpha"],
        learning_rate_init=1e-3,
        max_iter=300,
        shuffle=True,
        early_stopping=False,
        random_state=seed,
    )


def build_model(parameters: dict, seed: int, workers: int):
    del workers
    return make_pipeline(StandardScaler(), classifier(parameters, seed))


def build_preprocessed_model(parameters: dict, seed: int, workers: int):
    del workers
    return classifier(parameters, seed)


DEFINITION = ProbeDefinition(
    name="mlp",
    display_name="MLP",
    description="StandardScaler + one-hidden-layer ReLU MLP",
    search=search_space,
    build=build_model,
    build_preprocessed=build_preprocessed_model,
)
