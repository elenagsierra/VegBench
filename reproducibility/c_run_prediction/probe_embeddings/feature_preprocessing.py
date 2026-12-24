"""Training-fitted preprocessing for typed expert-derived features."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MISSING_CATEGORY = "__missing__"


def _normalize_categories(values):
    """Normalize category labels to strings with one explicit missing value."""
    frame = pd.DataFrame(values).astype(object)
    return np.asarray(
        [
            [MISSING_CATEGORY if pd.isna(value) else str(value) for value in row]
            for row in frame.to_numpy()
        ],
        dtype=object,
    )


def build_preprocessor(
    probe: str,
    continuous_columns: list[str],
    categorical_columns: list[str],
) -> ColumnTransformer:
    """Build probe-appropriate preprocessing fitted only on training rows."""
    transformers: list[tuple[str, Any, list[str]]] = []
    if continuous_columns:
        continuous_steps: list[tuple[str, Any]] = [
            (
                "imputer",
                SimpleImputer(
                    strategy="median", add_indicator=True, keep_empty_features=True
                ),
            )
        ]
        if probe in {"linear", "mlp"}:
            continuous_steps.append(("scaler", StandardScaler()))
        continuous_transformer = Pipeline(continuous_steps)
        transformers.append(("continuous", continuous_transformer, continuous_columns))
    if categorical_columns:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "normalize_categories",
                            FunctionTransformer(
                                _normalize_categories,
                                feature_names_out="one-to-one",
                            ),
                        ),
                        (
                            "one_hot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=True,
                                dtype=np.float32,
                            ),
                        ),
                    ]
                ),
                categorical_columns,
            )
        )
    return ColumnTransformer(transformers, sparse_threshold=1.0)


def preprocessing_metadata(
    *,
    probe: str,
    raw_columns: list[str],
    continuous_columns: list[str],
    categorical_columns: list[str],
    encoded_feature_count: int,
    preprocessor: ColumnTransformer | None,
) -> dict[str, Any]:
    """Describe raw types and any vocabulary learned from training rows."""
    categories: dict[str, list[Any]] = {}
    if preprocessor is not None and categorical_columns:
        encoder = preprocessor.named_transformers_["categorical"].named_steps["one_hot"]
        categories = {
            column: [
                value.item() if isinstance(value, np.generic) else value
                for value in values
            ]
            for column, values in zip(categorical_columns, encoder.categories_)
        }
    imputation_statistics: dict[str, Any] = {}
    missing_indicator_columns: list[str] = []
    if preprocessor is not None and continuous_columns:
        imputer = preprocessor.named_transformers_["continuous"].named_steps["imputer"]
        imputation_statistics = {
            column: (value.item() if isinstance(value, np.generic) else value)
            for column, value in zip(continuous_columns, imputer.statistics_)
        }
        missing_indicator_columns = [
            continuous_columns[index] for index in imputer.indicator_.features_
        ]
    return {
        "raw_feature_count": len(raw_columns),
        "encoded_feature_count": encoded_feature_count,
        "raw_columns": raw_columns,
        "continuous_columns": continuous_columns,
        "categorical_columns": categorical_columns,
        "categorical_vocabulary": categories,
        "continuous_imputation": (
            "training_median_with_indicator"
            if preprocessor is not None and continuous_columns
            else "not_applied"
        ),
        "continuous_imputation_statistics": imputation_statistics,
        "missing_indicator_columns": missing_indicator_columns,
        "categorical_missing_value": (
            MISSING_CATEGORY if categorical_columns else "not_applicable"
        ),
        "unknown_category_policy": (
            "ignore" if categorical_columns else "not_applicable"
        ),
        "continuous_scaling": (
            "standard"
            if preprocessor is not None and probe in {"linear", "mlp"}
            else "probe_default"
        ),
    }
