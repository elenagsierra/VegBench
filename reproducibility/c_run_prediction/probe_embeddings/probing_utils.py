"""Shared embedding loading, prediction, and experiment-path utilities."""

from __future__ import annotations

import json
import os
import random
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import softmax

if __package__:
    from ..paths import DEFAULT_DATA_VARIANT
else:
    SOURCE_ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(SOURCE_ROOT))
    from paths import DEFAULT_DATA_VARIANT

PIPELINE_VERSION = 1
EXTENDED_PIPELINE_VERSION = 3
EMBEDDING_CONFIG_FILENAME = "embedding.json"


@dataclass(frozen=True)
class FeatureSpec:
    """Either consecutive embedding columns or an explicit typed column list."""

    prefix: str | None = None
    count: int = 0
    digits: int = 0
    start: int = 0
    explicit_columns: tuple[str, ...] = ()
    categorical: tuple[str, ...] = ()
    allow_missing: bool = False

    @property
    def columns(self) -> list[str]:
        if self.explicit_columns:
            return list(self.explicit_columns)
        assert self.prefix is not None
        return [
            f"{self.prefix}{index:0{self.digits}d}"
            for index in range(self.start, self.start + self.count)
        ]

    @property
    def categorical_columns(self) -> list[str]:
        return list(self.categorical)

    @property
    def continuous_columns(self) -> list[str]:
        categorical = set(self.categorical)
        return [column for column in self.columns if column not in categorical]

    @property
    def requires_preprocessing(self) -> bool:
        """Whether values require a transformer fitted on the training fold."""
        return bool(self.explicit_columns) or self.allow_missing


@dataclass(frozen=True)
class ComponentRef:
    """A reference from a composite adapter to another adapter source."""

    embedding: str
    source: str


@dataclass(frozen=True)
class CompositeSource:
    """An ordered collection of component adapters joined by survey ID."""

    components: tuple[ComponentRef, ...]


SourceSpec = str | CompositeSource


@dataclass(frozen=True)
class EmbeddingConfig:
    """Declarative adapter for one embedding family."""

    name: str
    display_name: str
    config_path: Path
    repo_root: Path
    sources: dict[str, SourceSpec]
    default_source: str
    features: FeatureSpec | None
    required_values: dict[str, Any]

    def path_for(self, source: str, data_variant: str = DEFAULT_DATA_VARIANT) -> Path:
        try:
            configured_path = self.sources[source]
        except KeyError as error:
            available = ", ".join(self.sources)
            raise ValueError(
                f"Embedding {self.name!r} has no source {source!r}; "
                f"available sources: {available}"
            ) from error
        if not isinstance(configured_path, str):
            raise ValueError(
                f"Embedding {self.name!r} source {source!r} is composite and "
                "does not have a single path"
            )
        path = Path(configured_path)
        if not path.is_absolute() and path.parts and path.parts[0] in ("embeddings", "embeddings_fixed", "embeddings_coregistered"):
            base = Path(os.environ.get('VEGBENCH_EMBEDDINGS_DIR', str(
                self.repo_root / 'reproducibility/b_generate_inputs/ii_generate_embeddings')))
            # Explicit variant folders pin static products independently of the run's regime.
            folder = f'embeddings_{data_variant}' if path.parts[0] == 'embeddings' else path.parts[0]
            return base / folder / Path(*path.parts[1:])
        return path if path.is_absolute() else self.repo_root / path



@dataclass(frozen=True)
class LoadedFeatures:
    """One resolved feature table with typed columns and component provenance."""

    frame: pd.DataFrame
    columns: list[str]
    continuous_columns: list[str]
    categorical_columns: list[str]
    requires_preprocessing: bool
    component_paths: tuple[Path, ...]
    component_names: tuple[str, ...]
    component_feature_counts: tuple[int, ...]



def set_seed(seed: int) -> None:
    """Seed Python and NumPy; estimators receive the same seed separately."""
    random.seed(seed)
    np.random.seed(seed)


def load_embedding_config(path: Path, repo_root: Path) -> EmbeddingConfig:
    """Load and validate one per-embedding JSON adapter."""
    with path.open(encoding="utf-8") as file:
        values = json.load(file)

    required = {"name", "display_name", "sources", "default_source"}
    missing = sorted(required.difference(values))
    if missing:
        raise ValueError(f"{path} is missing keys: {', '.join(missing)}")

    sources = values["sources"]
    if not isinstance(sources, dict) or not sources:
        raise ValueError(f"{path}: sources must be a non-empty object")
    if values["default_source"] not in sources:
        raise ValueError(f"{path}: default_source must be present in sources")

    parsed_sources: dict[str, SourceSpec] = {}
    for source_name, source_value in sources.items():
        if isinstance(source_value, str):
            parsed_sources[str(source_name)] = source_value
            continue
        try:
            component_values = source_value["components"]
        except (KeyError, TypeError) as error:
            raise ValueError(
                f"{path}: source {source_name!r} must be a path string or "
                "an object containing components"
            ) from error
        if not isinstance(component_values, list) or not component_values:
            raise ValueError(f"{path}: source {source_name!r} has no components")
        components: list[ComponentRef] = []
        for component in component_values:
            try:
                reference = ComponentRef(
                    embedding=str(component["embedding"]),
                    source=str(component["source"]),
                )
            except (KeyError, TypeError) as error:
                raise ValueError(
                    f"{path}: invalid component in {source_name!r}"
                ) from error
            components.append(reference)
        if len(set(components)) != len(components):
            raise ValueError(f"{path}: source {source_name!r} repeats a component")
        parsed_sources[str(source_name)] = CompositeSource(tuple(components))

    feature_values = values.get("features")
    features = None
    if feature_values is not None:
        if not isinstance(feature_values, dict):
            raise ValueError(f"{path}: features must be an object")
        allow_missing = feature_values.get("allow_missing", False)
        if not isinstance(allow_missing, bool):
            raise ValueError(f"{path}: features.allow_missing must be a boolean")
        if "columns" in feature_values:
            columns = feature_values["columns"]
            categorical = feature_values.get("categorical", [])
            if (
                not isinstance(columns, list)
                or not columns
                or not all(isinstance(column, str) and column for column in columns)
            ):
                raise ValueError(f"{path}: features.columns must be non-empty strings")
            if len(set(columns)) != len(columns):
                raise ValueError(f"{path}: features.columns contains duplicates")
            if not isinstance(categorical, list) or not all(
                isinstance(column, str) for column in categorical
            ):
                raise ValueError(f"{path}: features.categorical must be a list")
            if len(set(categorical)) != len(categorical):
                raise ValueError(f"{path}: features.categorical contains duplicates")
            unknown = sorted(set(categorical).difference(columns))
            if unknown:
                raise ValueError(
                    f"{path}: categorical columns are not declared features: {unknown}"
                )
            features = FeatureSpec(
                explicit_columns=tuple(columns),
                categorical=tuple(categorical),
                allow_missing=allow_missing,
            )
        else:
            try:
                features = FeatureSpec(
                    prefix=str(feature_values["prefix"]),
                    count=int(feature_values["count"]),
                    digits=int(feature_values["digits"]),
                    start=int(feature_values.get("start", 0)),
                    allow_missing=allow_missing,
                )
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}: invalid features object") from error
            if features.count < 1 or features.digits < 1 or features.start < 0:
                raise ValueError(
                    f"{path}: feature count/digits must be positive and start non-negative"
                )

    if (
        any(isinstance(value, str) for value in parsed_sources.values())
        and features is None
    ):
        raise ValueError(f"{path}: direct sources require a features object")

    required_values = values.get("required_values", {})
    if not isinstance(required_values, dict):
        raise ValueError(f"{path}: required_values must be an object")

    return EmbeddingConfig(
        name=str(values["name"]),
        display_name=str(values["display_name"]),
        config_path=path.resolve(),
        repo_root=repo_root.resolve(),
        sources=parsed_sources,
        default_source=str(values["default_source"]),
        features=features,
        required_values=required_values,
    )


def discover_embedding_configs(
    adapters_root: Path, repo_root: Path
) -> dict[str, EmbeddingConfig]:
    """Discover adapters without requiring changes to shared Python code."""
    configs: dict[str, EmbeddingConfig] = {}
    for path in sorted(adapters_root.glob(f"*/{EMBEDDING_CONFIG_FILENAME}")):
        config = load_embedding_config(path, repo_root)
        if config.name in configs:
            raise ValueError(f"Duplicate embedding adapter name: {config.name}")
        configs[config.name] = config
    if not configs:
        raise ValueError(
            f"No {EMBEDDING_CONFIG_FILENAME} files found in {adapters_root}"
        )
    _validate_composite_configs(configs)
    return configs


def _validate_composite_configs(configs: dict[str, EmbeddingConfig]) -> None:
    """Validate references and cycles after all adapters have been discovered."""
    visited: set[tuple[str, str]] = set()

    def visit(name: str, source: str, stack: tuple[tuple[str, str], ...]) -> None:
        node = (name, source)
        if node in stack:
            chain = " -> ".join(f"{item[0]}:{item[1]}" for item in (*stack, node))
            raise ValueError(f"Composite embedding cycle: {chain}")
        if node in visited:
            return
        try:
            config = configs[name]
        except KeyError as error:
            raise ValueError(
                f"Composite references unknown embedding {name!r}"
            ) from error
        try:
            definition = config.sources[source]
        except KeyError as error:
            raise ValueError(
                f"Composite references unknown source {source!r} on {name!r}"
            ) from error
        if isinstance(definition, CompositeSource):
            if config.features is not None or config.required_values:
                raise ValueError(
                    f"{config.config_path}: composite adapters cannot declare top-level "
                    "features or required_values"
                )
            for component in definition.components:
                visit(component.embedding, component.source, (*stack, node))
        visited.add(node)

    for config in configs.values():
        for source in config.sources:
            visit(config.name, source, ())


def resolved_feature_paths(
    config: EmbeddingConfig,
    source: str,
    data_variant: str = DEFAULT_DATA_VARIANT,
    *,
    configs: dict[str, EmbeddingConfig] | None = None,
) -> list[Path]:
    """Resolve all leaf Parquet paths without reading their contents."""
    definition = config.sources[source]
    if isinstance(definition, str):
        return [config.path_for(source, data_variant)]
    if configs is None:
        configs = discover_embedding_configs(
            config.config_path.parent.parent, config.repo_root
        )
    paths: list[Path] = []
    for component in definition.components:
        paths.extend(
            resolved_feature_paths(
                configs[component.embedding],
                component.source,
                data_variant,
                configs=configs,
            )
        )
    return paths


def pipeline_version_for(
    config: EmbeddingConfig,
    source: str,
    *,
    configs: dict[str, EmbeddingConfig] | None = None,
) -> int:
    """Keep legacy adapters on v1 and version typed/composite adapters separately."""
    definition = config.sources[source]
    if isinstance(definition, CompositeSource):
        return EXTENDED_PIPELINE_VERSION
    assert config.features is not None
    return (
        EXTENDED_PIPELINE_VERSION
        if config.features.requires_preprocessing
        else PIPELINE_VERSION
    )


def load_features(
    config: EmbeddingConfig,
    source: str,
    data_variant: str = DEFAULT_DATA_VARIANT,
    *,
    configs: dict[str, EmbeddingConfig] | None = None,
    _stack: tuple[tuple[str, str], ...] = (),
) -> LoadedFeatures:
    """Load one direct adapter or recursively join a composite adapter."""
    try:
        definition = config.sources[source]
    except KeyError as error:
        available = ", ".join(config.sources)
        raise ValueError(
            f"Embedding {config.name!r} has no source {source!r}; available: {available}"
        ) from error
    if isinstance(definition, CompositeSource):
        if configs is None:
            configs = discover_embedding_configs(
                config.config_path.parent.parent, config.repo_root
            )
        node = (config.name, source)
        if node in _stack:
            raise ValueError(
                f"Composite embedding cycle encountered at {config.name}:{source}"
            )
        loaded_components: list[tuple[ComponentRef, LoadedFeatures]] = []
        for component in definition.components:
            try:
                component_config = configs[component.embedding]
            except KeyError as error:
                raise ValueError(
                    f"Composite references unknown embedding {component.embedding!r}"
                ) from error
            loaded_components.append(
                (
                    component,
                    load_features(
                        component_config,
                        component.source,
                        data_variant,
                        configs=configs,
                        _stack=(*_stack, node),
                    ),
                )
            )
        return _combine_features(config, loaded_components)

    path = config.path_for(source, data_variant)
    if not path.is_file():
        raise FileNotFoundError(f"{config.display_name} embeddings not found: {path}")

    assert config.features is not None
    feature_columns = config.features.columns
    filter_columns = list(config.required_values)
    requested_columns = list(
        dict.fromkeys(["survey_point_id", *filter_columns, *feature_columns])
    )
    try:
        frame = pd.read_parquet(path, columns=requested_columns)
    except Exception as error:
        raise ValueError(
            f"Could not read the columns declared by {config.config_path} from {path}"
        ) from error

    for column, expected in config.required_values.items():
        frame = frame[frame[column].eq(expected)]
    frame = frame.reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"No valid embeddings remain after adapter filters for {path}")
    if frame["survey_point_id"].duplicated().any():
        raise ValueError(f"{path} contains duplicate survey_point_id values")

    frame["survey_point_id"] = frame["survey_point_id"].astype(str)
    _validate_feature_values(
        frame,
        config.features.continuous_columns,
        config.features.categorical_columns,
        path,
        allow_missing=config.features.requires_preprocessing,
    )
    return LoadedFeatures(
        frame=frame[["survey_point_id", *feature_columns]],
        columns=feature_columns,
        continuous_columns=config.features.continuous_columns,
        categorical_columns=config.features.categorical_columns,
        requires_preprocessing=config.features.requires_preprocessing,
        component_paths=(path,),
        component_names=(config.name,),
        component_feature_counts=(len(feature_columns),),
    )


def _validate_feature_values(
    frame: pd.DataFrame,
    continuous_columns: list[str],
    categorical_columns: list[str],
    path: Path,
    *,
    allow_missing: bool,
) -> None:
    if continuous_columns:
        try:
            values = frame[continuous_columns].to_numpy(
                dtype=np.float32, copy=False, na_value=np.nan
            )
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{path} contains non-numeric continuous features"
            ) from error
        if np.isinf(values).any() or (not allow_missing and np.isnan(values).any()):
            raise ValueError(f"{path} contains non-finite continuous feature values")
    if (
        categorical_columns
        and not allow_missing
        and frame[categorical_columns].isna().any(axis=None)
    ):
        raise ValueError(f"{path} contains missing categorical feature values")


def _combine_features(
    config: EmbeddingConfig,
    components: list[tuple[ComponentRef, LoadedFeatures]],
) -> LoadedFeatures:
    """Namespace and join component tables with exact ID coverage."""
    first_ids = components[0][1].frame["survey_point_id"].astype(str)
    expected = set(first_ids)
    combined = pd.DataFrame({"survey_point_id": first_ids.reset_index(drop=True)})
    all_columns: list[str] = []
    continuous: list[str] = []
    categorical: list[str] = []
    paths: list[Path] = []
    names: list[str] = []
    feature_counts: list[int] = []
    requires_preprocessing = False

    for reference, loaded in components:
        frame = loaded.frame.copy()
        frame["survey_point_id"] = frame["survey_point_id"].astype(str)
        actual = set(frame["survey_point_id"])
        if actual != expected:
            missing = len(expected.difference(actual))
            extra = len(actual.difference(expected))
            raise ValueError(
                f"Composite {config.name!r} component {reference.embedding!r} has "
                f"incompatible survey coverage: missing={missing}, extra={extra}"
            )
        rename = {
            column: f"{reference.embedding}__{column}" for column in loaded.columns
        }
        renamed_columns = [rename[column] for column in loaded.columns]
        duplicates = sorted(set(all_columns).intersection(renamed_columns))
        if duplicates:
            raise ValueError(f"Composite feature-name collision: {duplicates}")
        frame = frame.rename(columns=rename)
        combined = combined.merge(
            frame[["survey_point_id", *renamed_columns]],
            on="survey_point_id",
            how="left",
            validate="one_to_one",
            sort=False,
        )
        all_columns.extend(renamed_columns)
        continuous.extend(rename[column] for column in loaded.continuous_columns)
        categorical.extend(rename[column] for column in loaded.categorical_columns)
        paths.extend(loaded.component_paths)
        names.extend(loaded.component_names)
        feature_counts.extend(loaded.component_feature_counts)
        requires_preprocessing = requires_preprocessing or loaded.requires_preprocessing

    return LoadedFeatures(
        frame=combined,
        columns=all_columns,
        continuous_columns=continuous,
        categorical_columns=categorical,
        requires_preprocessing=requires_preprocessing,
        component_paths=tuple(paths),
        component_names=tuple(names),
        component_feature_counts=tuple(feature_counts),
    )


def attach_features(
    rows: pd.DataFrame,
    features: pd.DataFrame,
    feature_columns: list[str],
    *,
    preserve_types: bool = False,
) -> tuple[pd.DataFrame, np.ndarray | pd.DataFrame]:
    """Attach embeddings by survey ID while preserving benchmark row order."""
    rows = rows.copy()
    rows["survey_point_id"] = rows["survey_point_id"].astype(str)
    merged = rows.merge(
        features,
        on="survey_point_id",
        how="left",
        validate="one_to_one",
        sort=False,
        indicator="_feature_merge",
    )
    missing = merged["_feature_merge"].eq("left_only")
    if missing.any():
        example = merged.loc[missing, "survey_point_id"].iloc[0]
        raise ValueError(
            f"Missing embeddings for {int(missing.sum())} benchmark rows; "
            f"first ID: {example}"
        )
    merged = merged.drop(columns="_feature_merge")
    if preserve_types:
        values = merged[feature_columns].copy()
    else:
        values = merged[feature_columns].to_numpy(dtype=np.float32, copy=False)
        if not np.isfinite(values).all():
            raise ValueError(
                "Attached features contain partially missing or non-finite values"
            )
    return merged, values


def predict_labels(model, features: np.ndarray) -> np.ndarray:
    """Predict labels while silencing a LightGBM/sklearn compatibility warning."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=(
                "X does not have valid feature names, but LGBMClassifier was fitted "
                "with feature names"
            ),
            category=UserWarning,
        )
        return np.asarray(model.predict(features), dtype=int)


def predict_with_confidence(
    model, features: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Predict labels and return maximum class probability or score confidence."""
    predictions = predict_labels(model, features)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=(
                "X does not have valid feature names, but LGBMClassifier was fitted "
                "with feature names"
            ),
            category=UserWarning,
        )
        if hasattr(model, "predict_proba"):
            probabilities = np.asarray(model.predict_proba(features))
        elif hasattr(model, "decision_function"):
            scores = np.asarray(model.decision_function(features))
            if scores.ndim == 1:
                scores = np.column_stack((-scores, scores))
            probabilities = softmax(scores, axis=1)
        else:
            return predictions, np.ones(len(predictions), dtype=float)
    return predictions, probabilities.max(axis=1)


def result_directory(
    output_root: Path,
    embedding_name: str,
    benchmark: Path,
    source: str,
    probe: str,
    target: str,
    budget: float,
    seed: int,
) -> Path:
    """Return the stable output location shared by trainer and launcher."""
    return (
        output_root
        / embedding_name
        / benchmark.parent.name
        / source
        / probe
        / target
        / f"budget_{round(budget * 100):03d}"
        / f"seed_{seed}"
    )


def json_ready(value: Any) -> Any:
    """Convert NumPy and tuple values into JSON-serializable values."""
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value
