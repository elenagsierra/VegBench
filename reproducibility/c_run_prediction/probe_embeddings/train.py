"""Tune, train, and evaluate one classifier on one embedding experiment."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parents[3]
PREDICTION_ROOT = Path(__file__).resolve().parent.parent
PROBE_ROOT = Path(__file__).resolve().parent
if __package__:
    from .classifiers import PROBES, get_probe, hyperparameter_candidates
    from .feature_preprocessing import build_preprocessor
    from .feature_preprocessing import preprocessing_metadata
    from ..checkpoint_utils import atomic_path, fingerprint, load_progress, save_progress
    from ..paths import add_data_variant_argument
    from ..multilabel_utils import evaluation_match, uses_label_overlap
    from ..prediction_utils import class_probabilities
    from ..prediction_utils import TARGET_COLUMNS
    from ..prediction_utils import load_splits
    from ..prediction_utils import save_classes, finish_prediction_run, PREDICTION_TOP_K
    from ..prediction_utils import save_json, save_predictions
    from ..prediction_utils import save_training_ids, validation_metrics
    from ..multilabel_utils import label_sets, training_label_indices, positive_targets, acceptable_metrics
    from ..prediction_utils import select_training_budget
    from .probing_utils import attach_features, pipeline_version_for
    from .probing_utils import discover_embedding_configs, json_ready
    from .probing_utils import LoadedFeatures, load_features, predict_labels
    from .probing_utils import result_directory, set_seed
else:
    sys.path.insert(0, str(PREDICTION_ROOT))
    sys.path.insert(0, str(PROBE_ROOT))

    from checkpoint_utils import atomic_path, fingerprint, load_progress, save_progress
    from classifiers import PROBES, get_probe, hyperparameter_candidates  # noqa: E402
    from feature_preprocessing import build_preprocessor  # noqa: E402
    from feature_preprocessing import preprocessing_metadata  # noqa: E402
    from paths import add_data_variant_argument  # noqa: E402
    from multilabel_utils import evaluation_match, uses_label_overlap  # noqa: E402
    from prediction_utils import class_probabilities  # noqa: E402
    from prediction_utils import TARGET_COLUMNS  # noqa: E402
    from prediction_utils import load_splits  # noqa: E402
    from prediction_utils import save_classes, finish_prediction_run, PREDICTION_TOP_K  # noqa: E402
    from prediction_utils import save_json, save_predictions  # noqa: E402
    from prediction_utils import save_training_ids, validation_metrics
    from multilabel_utils import label_sets, training_label_indices, positive_targets, acceptable_metrics
    from prediction_utils import select_training_budget  # noqa: E402
    from probing_utils import attach_features, pipeline_version_for  # noqa: E402
    from probing_utils import discover_embedding_configs, json_ready  # noqa: E402
    from probing_utils import LoadedFeatures, load_features, predict_labels  # noqa: E402
    from probing_utils import result_directory, set_seed  # noqa: E402

DEFAULT_BENCHMARK = REPO_ROOT / 'reproducibility/a_make_benchmark/ii_split/benchmark.csv'
DEFAULT_OUTPUT = REPO_ROOT / "reproducibility/c_run_prediction/results" / "probe_embeddings"


def embedding_configs():
    return discover_embedding_configs(PROBE_ROOT, REPO_ROOT)


def parse_args() -> argparse.Namespace:
    configs = embedding_configs()
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_variant_argument(parser)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--embedding-model", required=True, choices=sorted(configs))
    parser.add_argument(
        "--source",
        help="Embedding source; defaults to the adapter's default_source.",
    )
    parser.add_argument("--probe", required=True, choices=tuple(PROBES))
    parser.add_argument("--target", choices=TARGET_COLUMNS, default="alliance")
    parser.add_argument("--budget", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--fix-hyperparameters",
        action="store_true",
        help=(
            "Fit one benchmark-derived hyperparameter setting for the selected "
            "probe instead of evaluating its full search grid."
        ),
    )
    parser.add_argument("--csv-only", action="store_true", help="Save predictions and metadata without model files")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--workers", type=int, default=int(os.environ.get("SUBMITIT_CPUS_PER_TASK", 8))
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not 0 < args.budget <= 1:
        raise ValueError("budget must be in the interval (0, 1]")
    if args.workers < 1:
        raise ValueError("workers must be positive")


def experiment_config(
    args: argparse.Namespace,
    embedding,
    source: str,
    loaded: LoadedFeatures,
    target_column: str,
    class_count: int,
    train_size: int,
    feature_count: int,
    search_space: list[dict],
) -> dict:
    definition = get_probe(args.probe)
    return {
        "prediction_top_k": PREDICTION_TOP_K,
        "csv_only": args.csv_only,
        "pipeline_version": pipeline_version_for(embedding, source),
        "data_variant": args.data_variant,
        "embedding_model": embedding.name,
        "embedding_display_name": embedding.display_name,
        "embedding_adapter": str(embedding.config_path),
        "embeddings": (
            str(loaded.component_paths[0])
            if len(loaded.component_paths) == 1
            else [str(path) for path in loaded.component_paths]
        ),
        "embedding_components": list(loaded.component_names),
        "component_feature_counts": list(loaded.component_feature_counts),
        "source": source,
        "probe": definition.name,
        "probe_display_name": definition.display_name,
        "probe_description": definition.description,
        "benchmark": str(args.benchmark),
        "target": args.target,
        "target_column": target_column,
        "evaluation_match": evaluation_match(args.target),
        "class_count": class_count,
        "feature_count": feature_count,
        "feature_columns": loaded.columns,
        "continuous_columns": loaded.continuous_columns,
        "categorical_columns": loaded.categorical_columns,
        "feature_preprocessing_required": loaded.requires_preprocessing,
        "budget": args.budget,
        "train_size": train_size,
        "seed": args.seed,
        "workers": args.workers,
        "class_weight": None,
        "fix_hyperparameters": args.fix_hyperparameters,
        "selection_metric": "val/f1_macro",
        "search_space": json_ready(search_space),
    }




def train(args: argparse.Namespace, *, embedding=None, loaded=None, splits=None) -> Path:
    validate_args(args)
    set_seed(args.seed)
    if embedding is None:
        configs = embedding_configs()
        embedding = configs[args.embedding_model]
    else:
        configs = {embedding.name: embedding}
    source = args.source or embedding.default_source
    if loaded is None:
        loaded = load_features(embedding, source, args.data_variant, configs=configs)
    features = loaded.frame
    feature_columns = loaded.columns
    if splits is None:
        splits = load_splits(args.benchmark, args.target)
    allow_label_overlap = uses_label_overlap(args.target)
    train_rows = select_training_budget(splits.train, args.budget, args.seed)

    needs_preprocessing = loaded.requires_preprocessing
    train_rows, x_train_raw = attach_features(
        train_rows, features, feature_columns, preserve_types=needs_preprocessing
    )
    val_rows, x_val_raw = attach_features(
        splits.val, features, feature_columns, preserve_types=needs_preprocessing
    )
    test_rows, x_test_raw = attach_features(
        splits.test, features, feature_columns, preserve_types=needs_preprocessing
    )
    preprocessor = None
    if needs_preprocessing:
        preprocessor = build_preprocessor(
            args.probe, loaded.continuous_columns, loaded.categorical_columns
        )
        x_train = preprocessor.fit_transform(x_train_raw)
        x_val = preprocessor.transform(x_val_raw)
        x_test = preprocessor.transform(x_test_raw)
    else:
        x_train, x_val, x_test = x_train_raw, x_val_raw, x_test_raw
    y_train = train_rows["label_index"].to_numpy()
    y_val = val_rows["label_index"].to_numpy()
    if len(training_label_indices(train_rows)) < 2:
        raise ValueError("The selected training budget contains fewer than two classes")

    definition = get_probe(args.probe)
    search_space = hyperparameter_candidates(
        args.probe, len(train_rows), args.fix_hyperparameters
    )
    if not search_space:
        raise ValueError(f"No valid {args.probe} candidates for {len(train_rows)} rows")

    output = result_directory(
        args.output_root,
        embedding.name,
        args.benchmark,
        source,
        args.probe,
        args.target,
        args.budget,
        args.seed,
    )
    output.mkdir(parents=True, exist_ok=True)
    config = experiment_config(
        args,
        embedding,
        source,
        loaded,
        splits.target_column,
        len(splits.class_names),
        len(train_rows),
        len(feature_columns),
        search_space,
    )
    resume_path = output / "sweep_resume.joblib"
    identity = fingerprint(config, train_rows, val_rows, test_rows, files=loaded.component_paths)
    progress = load_progress(resume_path, identity)
    (output / "selection.json").unlink(missing_ok=True)
    save_json(config, output / "config.json")
    encoded_feature_count = int(x_train.shape[1])
    preprocessing = preprocessing_metadata(
        probe=args.probe,
        raw_columns=feature_columns,
        continuous_columns=loaded.continuous_columns,
        categorical_columns=loaded.categorical_columns,
        encoded_feature_count=encoded_feature_count,
        preprocessor=preprocessor,
    )
    save_json(preprocessing, output / "preprocessing.json")
    save_classes(splits.class_names, output / "classes.csv")
    save_training_ids(train_rows, output / "train_ids.csv")

    search_rows: list[dict] = []
    best_model = None
    best_parameters = None
    best_f1 = -1.0
    if progress is not None:
        search_rows = progress["rows"]
        best_model = progress["best_model"]
        best_parameters = progress["best_parameters"]
        best_f1 = progress["best_f1"]
        print(f"Resuming sweep after {len(search_rows)} candidates", flush=True)
    for candidate_index, parameters in enumerate(search_space):
        if candidate_index < len(search_rows):
            continue
        builder = (
            definition.build_preprocessed
            if needs_preprocessing and definition.build_preprocessed is not None
            else definition.build
        )
        model = builder(parameters, args.seed, args.workers)
        start = time.perf_counter()
        if "label_indices" in train_rows:
            if __package__:
                from .classifiers.acceptable_labels import AcceptableLabelClassifier
            else:
                from classifiers.acceptable_labels import AcceptableLabelClassifier
            if args.probe == 'lightgbm':
                model.set_params(objective='binary')
            model = AcceptableLabelClassifier(model,
                native_multioutput=args.probe in {'mlp', 'random_forest', 'knn', 'nearest_neighbors'},
                workers=args.workers)
            model.fit(x_train, positive_targets(train_rows, len(splits.class_names)))
        else:
            definition.fit(model, x_train, y_train, x_val, y_val)
        fit_seconds = time.perf_counter() - start
        predictions = predict_labels(model, x_val)
        metrics = validation_metrics(val_rows, predictions, splits.class_names)
        row = {
            "candidate": candidate_index,
            **json_ready(parameters),
            "fit_seconds": fit_seconds,
            "val_f1_macro": metrics["f1_macro"],
        }
        search_rows.append(row)
        print(
            f"Candidate {candidate_index + 1}/{len(search_space)} "
            f"{parameters}: val macro-F1={metrics['f1_macro']:.4f} "
            f"({fit_seconds:.1f}s)", flush=True
        )
        if metrics["f1_macro"] > best_f1:
            best_model = model
            best_parameters = parameters
            best_f1 = metrics["f1_macro"]
        save_progress(resume_path, {
            "identity": identity, "rows": search_rows, "best_model": best_model,
            "best_parameters": best_parameters, "best_f1": best_f1,
        })
        with atomic_path(output / "hyperparameter_search.csv") as temporary:
            pd.DataFrame(search_rows).to_csv(temporary, index=False)

    assert best_model is not None and best_parameters is not None
    pd.DataFrame(search_rows).to_csv(
        output / "hyperparameter_search.csv", index=False
    )
    deployed_model = (
        Pipeline(
            [("feature_preprocessing", preprocessor), ("classifier", best_model)]
        )
        if preprocessor is not None
        else best_model
    )
    if not args.csv_only:
        joblib.dump(deployed_model, output / "model.joblib")

    evaluation = {
        "train": (train_rows, x_train_raw if preprocessor is not None else x_train),
        "val": (val_rows, x_val_raw if preprocessor is not None else x_val),
        "test": (test_rows, x_test_raw if preprocessor is not None else x_test),
    }
    for split_name, (rows, x) in evaluation.items():
        probabilities, probability_classes = class_probabilities(deployed_model, x)
        save_predictions(
            rows, probabilities, splits.class_names,
            output / f"{split_name}_predictions.csv",
            training_labels=training_label_indices(train_rows),
            probability_classes=probability_classes,
        )
    finish_prediction_run(output, {
        "best_parameters": json_ready(best_parameters),
        "best_val_f1_macro": best_f1,
        "selection_metric_scope": "all_validation_rows_full_benchmark_vocabulary",
    }, csv_only=args.csv_only)


    resume_path.unlink(missing_ok=True)
    print(f"Wrote results to {output}")
    return output


def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    train(parse_args())


if __name__ == "__main__":
    main()
