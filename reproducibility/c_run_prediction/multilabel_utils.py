"""Utilities for evaluating targets that contain acceptable alternative labels."""

from __future__ import annotations

from collections.abc import Sequence
import re

import numpy as np


COMBINATION_TARGETS = frozenset({"calveg", "cwhr", "whr13"})
LABEL_SEPARATORS = r"[,;]"
EXACT_MATCH = "exact"
ANY_LABEL_OVERLAP = "any_atomic_label_v3"


def uses_label_overlap(target: str) -> bool:
    """Return whether a prediction may match any component of the target label."""
    return target in COMBINATION_TARGETS


def evaluation_match(target: str) -> str:
    """Return the persisted evaluation mode for a prediction target."""
    return ANY_LABEL_OVERLAP if uses_label_overlap(target) else EXACT_MATCH


def split_label(label: object) -> tuple[str, ...]:
    """Split comma- or semicolon-separated alternatives into trimmed components."""
    return tuple(
        part.strip()
        for part in re.split(LABEL_SEPARATORS, str(label))
        if part.strip()
    )


def overlapping_components(
    true_label: object, predicted_label: object
) -> tuple[str, ...]:
    """Return true-label components also present in the predicted label."""
    predicted = set(split_label(predicted_label))
    return tuple(part for part in split_label(true_label) if part in predicted)


def overlap_correct_mask(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    class_names: Sequence[str],
) -> np.ndarray:
    """Mark rows correct when true and predicted labels share a component."""
    true = np.asarray(y_true, dtype=int)
    predicted = np.asarray(y_pred, dtype=int)
    if true.shape != predicted.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if true.ndim != 1:
        raise ValueError("y_true and y_pred must be one-dimensional")

    class_count = len(class_names)
    if (
        ((true < 0) | (true >= class_count)).any()
        or ((predicted < 0) | (predicted >= class_count)).any()
    ):
        raise ValueError("Label index is outside the class_names vocabulary")

    components = [set(split_label(label)) for label in class_names]
    return np.fromiter(
        (
            bool(components[true_index] & components[predicted_index])
            for true_index, predicted_index in zip(true, predicted)
        ),
        dtype=bool,
        count=len(true),
    )


def credit_overlapping_predictions(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    class_names: Sequence[str],
) -> np.ndarray:
    """Map overlapping predictions to their true class for multiclass scoring."""
    true = np.asarray(y_true, dtype=int)
    credited = np.asarray(y_pred, dtype=int).copy()
    correct = overlap_correct_mask(true, credited, class_names)
    credited[correct] = true[correct]
    return credited


def label_sets(rows):
    """Atomic class indices accepted as ground truth for each survey."""
    return [tuple(values) for values in rows.label_indices] if 'label_indices' in rows else [(int(i),) for i in rows.label_index]


def training_label_indices(rows):
    return np.array(sorted({i for values in label_sets(rows) for i in values}), dtype=int)


def positive_targets(rows, class_count):
    targets = np.zeros((len(rows), class_count), dtype=np.float32)
    for index, values in enumerate(label_sets(rows)):
        targets[index, list(values)] = 1
    return targets


def acceptable_confusion(truth, predictions, class_count, training_labels=None):
    """Each survey contributes one unit; any accepted prediction receives full credit.

    Distribute that unit equally across its eligible positive labels, without
    choosing an arbitrary primary ground-truth label for macro metrics.
    """
    seen = set(range(class_count)) if training_labels is None else set(training_labels)
    matrix = np.zeros((class_count, class_count), dtype=float)
    eligible = np.array([bool(set(values) & seen) for values in truth])
    for values, prediction, keep in zip(truth, predictions, eligible):
        if not keep:
            continue
        accepted = set(values)
        values = sorted(accepted & seen)
        correct = prediction in accepted
        for label in values:
            matrix[label, label if correct else prediction] += 1 / len(values)
    return matrix, eligible


def acceptable_metrics(truth, predictions, class_count, training_labels=None):
    matrix, eligible = acceptable_confusion(truth, predictions, class_count, training_labels)
    support = matrix.sum(axis=1)
    selected = np.flatnonzero(support) if training_labels is not None else np.arange(class_count)
    count = int(eligible.sum())
    result = dict(total_rows=len(truth), evaluated_rows=count, excluded_unseen_class_rows=len(truth)-count,
                  evaluated_class_count=int((support > 0).sum()))
    result['accuracy'] = float(matrix.trace() / count) if count else None
    tp = matrix.diagonal()
    precision = np.divide(tp, matrix.sum(axis=0), out=np.zeros(class_count), where=matrix.sum(axis=0)>0)
    recall = np.divide(tp, support, out=np.zeros(class_count), where=support>0)
    f1 = np.divide(2*precision*recall, precision+recall, out=np.zeros(class_count), where=precision+recall>0)
    for metric, values in [('precision', precision), ('recall', recall), ('f1', f1)]:
        result[f'{metric}_macro'] = float(values[selected].mean()) if count else None
        result[f'{metric}_weighted'] = float(np.average(values, weights=support)) if count else None
        result[f'{metric}_micro'] = result['accuracy']
    return result
