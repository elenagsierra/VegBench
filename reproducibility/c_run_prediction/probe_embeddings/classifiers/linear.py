"""Conventional multinomial logistic-regression linear probe."""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .base import ProbeDefinition


def search_space(_train_size: int) -> list[dict]:
    return [{"C": value} for value in (0.01, 0.1, 1.0, 10.0, 100.0)]


def classifier(parameters: dict, seed: int) -> LogisticRegression:
    return LogisticRegression(
        C=parameters["C"],
        solver="lbfgs",
        fit_intercept=True,
        max_iter=2_000,
        random_state=seed,
    )


def build_model(parameters: dict, seed: int, workers: int):
    del workers
    return make_pipeline(StandardScaler(), classifier(parameters, seed))


def build_preprocessed_model(parameters: dict, seed: int, workers: int):
    del workers
    return classifier(parameters, seed)


DEFINITION = ProbeDefinition(
    name="linear",
    display_name="Linear probe",
    description="StandardScaler + L2 multinomial logistic regression",
    search=search_space,
    build=build_model,
    build_preprocessed=build_preprocessed_model,
)
