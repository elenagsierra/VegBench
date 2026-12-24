"""Shared data splitting, sampling, and evaluation helpers."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_recall_fscore_support

if __package__:
    from .multilabel_utils import uses_label_overlap, split_label, label_sets, training_label_indices, acceptable_metrics
    from .multilabel_utils import credit_overlapping_predictions
else:
    from multilabel_utils import uses_label_overlap, split_label, label_sets, training_label_indices, acceptable_metrics
    from multilabel_utils import credit_overlapping_predictions


TARGET_COLUMNS = {
    'association': 'Association', 'alliance': 'Alliance', 'group': 'Group',
    'macrogroup': 'Macrogroup', 'division': 'Division', 'formation': 'Formation',
    'formation_subclass': 'Formation_Subclass', 'formation_class': 'Formation_Class',
    'cwhr': 'CWHR', 'calveg': 'CalVeg', 'whr13': 'WHR13',
}
PREDICTION_TOP_K = 30
EVALUATION_SPLITS = ('train', 'val', 'test')
TEST_SPLITS = ('test', 'test_strat', 'test_aa')


@dataclass(frozen=True)
class SplitData:
    """Labeled benchmark rows and their shared class ordering."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    class_names: list[str]
    target_column: str


def load_splits(benchmark: Path | pd.DataFrame, target: str) -> SplitData:
    """Load one target, combining test cohorts while retaining original split labels."""
    target_column = TARGET_COLUMNS.get(target, target)
    columns = ['SurveyID', 'split', target_column]
    frame = (benchmark[columns].copy() if isinstance(benchmark, pd.DataFrame)
             else pd.read_csv(benchmark, usecols=columns, dtype={'SurveyID': str}))
    frame = frame.rename(columns={'SurveyID': 'survey_point_id'})
    frame = frame[
        frame["split"].isin(("train", "val", *TEST_SPLITS)) & frame[target_column].notna()
    ].copy()

    if frame.empty:
        raise ValueError(f"No labeled {target_column} rows found in {benchmark}")
    if frame["survey_point_id"].duplicated().any():
        raise ValueError("survey_point_id must be unique across benchmark splits")

    # The complete benchmark vocabulary keeps validation/test-only labels valid.
    atomic = uses_label_overlap(target)
    class_names = (sorted({part for value in frame[target_column].astype(str) for part in split_label(value)})
                   if atomic else sorted(frame[target_column].astype(str).unique()))
    class_to_index = {name: index for index, name in enumerate(class_names)}
    frame["label"] = frame[target_column].astype(str)
    if atomic:
        frame["label_indices"] = frame["label"].map(lambda value: tuple(sorted({class_to_index[p] for p in split_label(value)})))
        frame = frame.loc[frame.label_indices.map(bool)].copy()
        frame["label_index"] = frame.label_indices.map(lambda values: values[0])
    else:
        frame["label_index"] = frame["label"].map(class_to_index).astype(int)

    splits = {
        name: frame[frame["split"].isin(TEST_SPLITS) if name == "test"
                    else frame["split"].eq(name)].reset_index(drop=True)
        for name in EVALUATION_SPLITS
    }
    empty = [name for name, split in splits.items() if split.empty]
    if empty:
        raise ValueError(f"Empty labeled split(s) for {target_column}: {', '.join(empty)}")

    return SplitData(
        train=splits["train"],
        val=splits["val"],
        test=splits["test"],
        class_names=class_names,
        target_column=target_column,
    )


def select_training_budget(
    train: pd.DataFrame, fraction: float, seed: int
) -> pd.DataFrame:
    """Return a deterministic, nested, approximately stratified subset."""
    if not 0 < fraction <= 1:
        raise ValueError("budget must be in the interval (0, 1]")

    size = len(train) if fraction == 1 else max(1, math.floor(len(train) * fraction))
    rng = np.random.default_rng(seed)
    ordered_rows: list[tuple[float, float, int]] = []

    if "label_indices" in train:
        ranks = {index: float('inf') for index in train.index}
        for label in training_label_indices(train):
            indices = np.array([index for index, values in train.label_indices.items() if label in values])
            rng.shuffle(indices)
            for rank, index in enumerate(indices):
                ranks[index] = min(ranks[index], rank / len(indices))
        ordered_rows = [(rank, rng.random(), index) for index, rank in ranks.items()]
    else:
        for _, group in train.groupby("label_index", sort=True):
            indices = group.index.to_numpy().copy()
            rng.shuffle(indices)
            for rank, index in enumerate(indices):
                # Every class receives its first sample before any class receives its
                # second; later samples are spread approximately by class frequency.
                ordered_rows.append((rank / len(indices), rng.random(), int(index)))
    ordered_rows.sort()
    selected_indices = [row[2] for row in ordered_rows[:size]]
    return train.loc[selected_indices].reset_index(drop=True)


def classification_metrics(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
    num_classes: int,
    *,
    class_names: list[str] | None = None,
    allow_label_overlap: bool = False,
    training_labels: list[int] | np.ndarray | None = None,
) -> dict[str, float | int | None]:
    """Optionally restrict rows and averaged classes to train/evaluation overlap."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = np.arange(num_classes)
    counts = {}
    if training_labels is not None:
        mask = np.isin(y_true, training_labels)
        counts = {"total_rows": len(y_true), "evaluated_rows": int(mask.sum()),
                  "excluded_unseen_class_rows": int((~mask).sum())}
        y_true, y_pred = y_true[mask], y_pred[mask]
        labels = np.unique(y_true)
        counts["evaluated_class_count"] = len(labels)
        if not len(y_true):
            return {"accuracy": None, **{
                f"{metric}_{average}": None
                for average in ("macro", "micro", "weighted")
                for metric in ("precision", "recall", "f1")
            }, **counts}
    if allow_label_overlap:
        if class_names is None:
            raise ValueError("class_names are required when label overlap is enabled")
        if len(class_names) != num_classes:
            raise ValueError("num_classes must match the class_names vocabulary")
        y_pred = credit_overlapping_predictions(y_true, y_pred, class_names)
    metrics = {"accuracy": float(accuracy_score(y_true, y_pred)), **counts}
    for average in ("macro", "micro", "weighted"):
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=labels,
            average=average,
            zero_division=0,
        )
        metrics[f"precision_{average}"] = float(precision)
        metrics[f"recall_{average}"] = float(recall)
        metrics[f"f1_{average}"] = float(f1)
    return metrics


def class_probabilities(model, features) -> tuple[np.ndarray, np.ndarray]:
    """Use training-time confidence semantics and the estimator's class order."""
    if hasattr(model, "predict_proba"):
        probabilities = np.asarray(model.predict_proba(features))
    elif hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(features))
        if scores.ndim == 1:
            scores = np.column_stack((-scores, scores))
        probabilities = softmax(scores, axis=1)
    else:
        raise ValueError("Model exposes neither probabilities nor decision scores")
    return probabilities, np.asarray(model.classes_, dtype=int)


def ranked_columns(probabilities, class_indices, class_names, k):
    probabilities = np.asarray(probabilities)
    class_indices = np.asarray(class_indices)
    if (probabilities.ndim != 2 or probabilities.shape[1] != len(class_indices)
            or not len(class_indices) or not np.isfinite(probabilities).all()):
        raise ValueError("Invalid class probability matrix")
    if (len(np.unique(class_indices)) != len(class_indices)
            or np.any(class_indices < 0) or np.any(class_indices >= len(class_names))):
        raise ValueError("Estimator class indices do not match classes.csv")
    # Stable sorting resolves equal scores in the estimator's class order.
    order = np.argsort(-probabilities, axis=1, kind="stable")[:, :k]
    scores = np.take_along_axis(probabilities, order, axis=1)
    indices = class_indices[order]
    names = np.asarray(class_names, dtype=object)[indices]
    result = {}
    for rank in range(k):
        suffix = "" if rank == 0 else f"_{rank + 1}"
        available = rank < order.shape[1]
        if rank == 0:
            result["predicted_label_index"] = indices[:, 0]
        result[f"predicted_label{suffix}"] = names[:, rank] if available else None
        result[f"confidence{suffix}"] = scores[:, rank] if available else np.nan
    return pd.DataFrame(result)


def save_classes(class_names: list[str], output: Path) -> None:
    """Save the exact model-output-to-label mapping."""
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"label_index": range(len(class_names)), "label": class_names}
    ).to_csv(output, index=False)


def save_predictions(
    rows: pd.DataFrame,
    probabilities: np.ndarray,
    class_names: list[str],
    output: Path,
    *,
    training_labels: list[int] | np.ndarray,
    probability_classes: np.ndarray | None = None,
) -> None:
    """Save cohort membership, ground truth, and top-30 labels and scores."""
    predictions = rows[["survey_point_id", "split", "label_index", "label"]].rename(
        columns={"label_index": "true_label_index", "label": "true_label"}
    ).copy()
    if "label_indices" in rows:
        predictions["true_label_indices"] = [json.dumps(list(values)) for values in rows.label_indices]
    training_labels = set(training_labels)
    predictions["true_class_in_train"] = [bool(set(values) & training_labels) for values in label_sets(rows)]
    indices = np.arange(len(class_names)) if probability_classes is None else probability_classes
    ranked = ranked_columns(probabilities, indices, class_names, PREDICTION_TOP_K)
    if len(ranked) != len(predictions):
        raise ValueError("Probability count differs from prediction row count")
    for column in ranked:
        predictions[column] = ranked[column].to_numpy()
    output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output, index=False)


def save_json(values: dict, output: Path) -> None:
    """Save a human-readable JSON object."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        json.dump(values, file, indent=2, sort_keys=True)
        file.write("\n")


def finish_prediction_run(output: Path, selection: dict, *, csv_only: bool) -> None:
    """Record completion only after predictions and optional model files are saved."""
    if csv_only:
        for name in ("model.joblib", "checkpoint.pt"):
            (output / name).unlink(missing_ok=True)
    save_json(selection, output / "selection.json")


def save_training_ids(rows, output):
    frame = rows[["survey_point_id", "label_index", "label"]].copy()
    if "label_indices" in rows:
        frame["label_indices"] = [json.dumps(list(values)) for values in rows.label_indices]
    frame.to_csv(output, index=False)


def validation_metrics(rows, predictions, class_names):
    if "label_indices" in rows:
        return acceptable_metrics(label_sets(rows), predictions, len(class_names))
    return classification_metrics(rows.label_index.to_numpy(), predictions, len(class_names), class_names=class_names)
