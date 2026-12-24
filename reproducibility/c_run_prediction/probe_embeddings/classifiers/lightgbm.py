"""Deterministic multiclass LightGBM probe."""

from __future__ import annotations

import numpy as np

from .base import ProbeDefinition


def search_space(_train_size: int) -> list[dict]:
    return [
        {"num_leaves": num_leaves, "min_child_samples": min_child_samples}
        for num_leaves in (15, 31)
        for min_child_samples in (10, 20)
    ]


def build_model(parameters: dict, seed: int, workers: int):
    try:
        from lightgbm import LGBMClassifier
    except ImportError as error:
        raise RuntimeError(
            "The LightGBM probe requires the project's lightgbm dependency"
        ) from error

    return LGBMClassifier(
        objective="multiclass",
        n_estimators=1_000,
        learning_rate=0.05,
        num_leaves=parameters["num_leaves"],
        min_child_samples=parameters["min_child_samples"],
        class_weight=None,
        n_jobs=workers,
        random_state=seed,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )


def fit_model(model, x_train, y_train, x_val, y_val):
    """Early-stop on validation rows whose labels occur in this budget."""
    import lightgbm as lgb

    seen = np.isin(y_val, np.unique(y_train))
    if seen.any() and np.unique(y_val[seen]).size > 1:
        return model.fit(
            x_train,
            y_train,
            eval_set=[(x_val[seen], y_val[seen])],
            eval_metric="multi_logloss",
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
    return model.fit(x_train, y_train)


DEFINITION = ProbeDefinition(
    name="lightgbm",
    display_name="LightGBM",
    description="Deterministic multiclass GBDT with validation early stopping",
    search=search_space,
    build=build_model,
    fit=fit_model,
)
