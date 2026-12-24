"""Compute evaluation metrics from completed prediction runs, without loading models."""
from __future__ import annotations

from collections import Counter
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PREDICTION_ROOT = HERE.parent / 'c_run_prediction'
if __package__ == 'vegbench.analysis':
    from ..core.multilabel_utils import split_label, uses_label_overlap, acceptable_metrics, acceptable_confusion
    from ..core.prediction_utils import classification_metrics, save_json, TEST_SPLITS
    from ..core.multilabel_utils import credit_overlapping_predictions
    from ..core.paths import DEFAULT_OUTPUT
else:
    sys.path.insert(0, str(PREDICTION_ROOT))
    from multilabel_utils import split_label, uses_label_overlap, acceptable_metrics, acceptable_confusion
    from prediction_utils import classification_metrics, save_json, TEST_SPLITS
    from multilabel_utils import credit_overlapping_predictions
    from paths import DEFAULT_OUTPUT
from sklearn.metrics import confusion_matrix


HIERARCHY_TARGETS = ("formation_class", "formation_subclass", "formation", "division",
                     "macrogroup", "group", "alliance", "association")
HIERARCHY_COLUMNS = dict(zip(HIERARCHY_TARGETS, (
    "Formation_Class", "Formation_Subclass", "Formation", "Division",
    "Macrogroup", "Group", "Alliance", "Association")))
TRAINING_REGIMES = ('fixed_all_years', 'fixed_s2', 'coregistered_s2')


def input_metadata(run: Path, config: dict) -> dict:
    """Keep the training setup separate from the imagery used for inference."""
    regime = config.get('training_regime')
    if regime is None:
        regime = next((part for part in reversed(run.parts) if part in TRAINING_REGIMES), None)
    return dict(training_regime=regime,
                training_run=config.get('training_run', str(run)),
                training_data_variant=config.get('training_data_variant', config['data_variant']),
                test_data_variant=config['data_variant'],
                inference_only=config.get('inference_only', False))


def clean_hierarchy_value(value: object) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    return text or None

def prediction_hierarchy_paths(benchmark: pd.DataFrame) -> dict[str, dict[str, tuple[str | None, ...]]]:
    """Map every class label to its modal path, preferring training paths."""
    if 'split' not in benchmark:
        raise ValueError("Benchmark CSV must contain a 'split' column")
    train = benchmark[benchmark['split'].eq('train')]
    paths_by_target: dict[str, dict[str, tuple[str | None, ...]]] = {}
    for target_index, target in enumerate(HIERARCHY_TARGETS):
        levels = HIERARCHY_TARGETS[:target_index + 1]
        columns = [HIERARCHY_COLUMNS[level] for level in levels]
        missing = sorted(set(columns) - set(benchmark.columns))
        if missing:
            raise ValueError(f'Benchmark CSV lacks hierarchy columns: {missing}')
        selected: dict[str, tuple[str | None, ...]] = {}
        for rows in (benchmark, train):
            counts: dict[str, Counter[tuple[str | None, ...]]] = {}
            for values in rows[columns].itertuples(index=False, name=None):
                path = tuple((clean_hierarchy_value(value) for value in values))
                label = path[-1]
                if label is not None:
                    counts.setdefault(label, Counter())[path] += 1
            selected.update({label: sorted(counter.items(), key=lambda item: (-item[1], str(item[0])))[0][0] for label, counter in counts.items()})
        paths_by_target[target] = selected
    return paths_by_target

def add_hierarchy_overlap_counts(predictions: pd.DataFrame, target: str, paths_by_target: dict[str, dict[str, tuple[str | None, ...]]]) -> pd.DataFrame:
    """Attach node totals used by micro ancestor-set hierarchical F1."""
    if target not in HIERARCHY_TARGETS:
        raise ValueError(f'Unsupported hierarchy target: {target}')
    target_index = HIERARCHY_TARGETS.index(target)
    levels = HIERARCHY_TARGETS[:target_index + 1]
    paths = paths_by_target[target]
    predicted_labels = predictions['predicted_label'].astype(str)
    predicted_path = predicted_labels.map(paths)
    exact = predicted_labels.eq(predictions['true_label'].astype(str))
    missing = predicted_path.isna() & ~exact
    if missing.any():
        labels = sorted(predicted_labels[missing].unique())
        raise ValueError(f'No hierarchy path for predicted {target} labels: {labels}')
    overlap = pd.Series(0, index=predictions.index, dtype='int16')
    true_nodes = pd.Series(0, index=predictions.index, dtype='int16')
    predicted_nodes = pd.Series(0, index=predictions.index, dtype='int16')
    for level_index, level in enumerate(levels):
        truth = predictions[HIERARCHY_COLUMNS[level]].map(clean_hierarchy_value)
        predicted = predicted_path.map(lambda path: path[level_index] if isinstance(path, tuple) else None)
        predicted = predicted.where(~exact, truth)
        true_nodes += truth.notna().astype('int16')
        predicted_nodes += predicted.notna().astype('int16')
        overlap += (truth.notna() & truth.eq(predicted)).astype('int16')
    enriched = predictions.copy()
    enriched['_hierarchy_overlap'] = overlap
    enriched['_hierarchy_true_nodes'] = true_nodes
    enriched['_hierarchy_predicted_nodes'] = predicted_nodes
    return enriched

def aa_scores(frame: pd.DataFrame, paths_by_target: dict[str, dict[str, tuple[str | None, ...]]]) -> pd.Series:
    """Return Alliance AA scores: exact=5, Group=4, Macrogroup=3, etc."""
    predicted_labels = frame['predicted_label'].astype(str)
    true_labels = frame['true_label'].astype(str)
    exact = predicted_labels.eq(true_labels)
    predicted_paths = predicted_labels.map(paths_by_target['alliance'])
    missing = predicted_paths.isna() & ~exact
    if missing.any():
        labels = sorted(predicted_labels[missing].unique())
        raise ValueError(f'No hierarchy path for predicted Alliance labels: {labels}')
    score = pd.Series(0, index=frame.index, dtype='int8')
    score.loc[exact] = 5
    remaining = ~exact
    alliance_index = HIERARCHY_TARGETS.index('alliance')
    if any((len(path) != alliance_index + 1 for path in paths_by_target['alliance'].values())):
        raise ValueError('Alliance hierarchy paths do not match the target order')
    for level, points in (('group', 4), ('macrogroup', 3), ('division', 2), ('formation', 1)):
        level_index = HIERARCHY_TARGETS.index(level)
        truth = frame[HIERARCHY_COLUMNS[level]].map(clean_hierarchy_value)
        predicted = predicted_paths.map(lambda path: path[level_index] if isinstance(path, tuple) else None)
        matches = remaining & truth.notna() & truth.eq(predicted)
        score.loc[matches] = points
        remaining &= ~matches
    return score


def score_predictions(frame, class_names, training_labels, overlap):
    """Apply the same evaluation rules independently within each cohort."""
    true = frame.true_label_index.to_numpy(dtype=int)
    predicted = frame.predicted_label_index.to_numpy(dtype=int)
    atomic_truth = ([tuple(json.loads(value)) for value in frame.true_label_indices]
                    if 'true_label_indices' in frame else None)
    if atomic_truth is not None:
        result = acceptable_metrics(atomic_truth, predicted, len(class_names), training_labels)
    else:
        result = classification_metrics(true, predicted, len(class_names), class_names=class_names,
                                        allow_label_overlap=overlap, training_labels=training_labels)
    result['balanced_accuracy'] = result['recall_macro']
    classes = result['evaluated_class_count']
    result['chance_adjusted_balanced_accuracy'] = (
        (result['balanced_accuracy'] - 1 / classes) / (1 - 1 / classes)
        if classes > 1 else None)
    eligible = (np.array([bool(set(values) & set(training_labels)) for values in atomic_truth])
                if atomic_truth is not None else np.isin(true, training_labels))
    correct = np.zeros(len(frame), dtype=bool)
    for rank in range(1, 31):
        column = 'predicted_label' if rank == 1 else f'predicted_label_{rank}'
        labels = frame[column].astype(str).to_numpy()
        if overlap:
            correct |= np.array([bool(set(split_label(a)) & set(split_label(b)))
                                 for a, b in zip(frame.true_label, labels)])
        else:
            correct |= labels == frame.true_label.astype(str).to_numpy()
        if rank in (1, 5, 10, 30):
            result[f'top_{rank}_accuracy'] = float(correct[eligible].mean()) if eligible.any() else None
    if atomic_truth is not None:
        matrix, _ = acceptable_confusion(atomic_truth, predicted, len(class_names), training_labels)
        return result, (matrix, None)
    return result, (true[eligible], predicted[eligible])


def hierarchy_metrics(frame, benchmark, target, training_labels, class_names, paths):
    eligible = np.isin(frame.true_label_index.to_numpy(dtype=int), training_labels)
    selected = frame.loc[eligible].copy()
    result = {"hierarchical_f1": None}
    if target == "alliance":
        result.update(aa_score_mean_0_to_5=None, hierarchical_accuracy=None)
    if selected.empty:
        return result
    columns = ["SurveyID", *HIERARCHY_COLUMNS.values()]
    metadata = benchmark[columns].rename(columns={"SurveyID": "survey_point_id"})
    selected = selected.merge(metadata, on="survey_point_id", how="left", validate="one_to_one", indicator=True)
    if not selected["_merge"].eq("both").all():
        raise ValueError("Prediction IDs missing from saved benchmark hierarchy")
    truth = selected[HIERARCHY_COLUMNS[target]].astype(str)
    if not truth.eq(selected.true_label).all():
        raise ValueError("Saved prediction truth differs from benchmark hierarchy")
    enriched = add_hierarchy_overlap_counts(selected, target, paths)
    denominator = float(enriched._hierarchy_true_nodes.sum() + enriched._hierarchy_predicted_nodes.sum())
    result["hierarchical_f1"] = float(2 * enriched._hierarchy_overlap.sum() / denominator) if denominator else 0.
    if target == "alliance":
        score = float(aa_scores(selected, paths).mean())
        result.update(aa_score_mean_0_to_5=score, hierarchical_accuracy=score / 5)
    return result


def save_confusion_matrix(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
    class_names: list[str],
    output: Path,
    *,
    allow_label_overlap: bool = False,
) -> None:
    """Save a square count matrix with stable label order."""
    if allow_label_overlap:
        y_pred = credit_overlapping_predictions(y_true, y_pred, class_names)
    labels = np.arange(len(class_names))
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    frame = pd.DataFrame(matrix, index=class_names, columns=class_names)
    frame.index.name = "true_label"
    frame.columns.name = "predicted_label"
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output)


def evaluate_run(run: Path, destination: Path, *, check_only: bool = False) -> list[dict]:
    config = json.loads((run / 'config.json').read_text())
    inputs = input_metadata(run, config)
    classes = pd.read_csv(run / 'classes.csv', dtype={'label': str}, keep_default_na=False)
    class_names = classes.label.astype(str).tolist()
    if classes.label_index.tolist() != list(range(len(classes))) or len(set(class_names)) != len(classes):
        raise ValueError(f'{run}: invalid class vocabulary')
    train = pd.read_csv(run / 'train_ids.csv', dtype={'survey_point_id': str}, keep_default_na=False)
    training_labels = (np.array(sorted({i for value in train.label_indices for i in json.loads(value)}), dtype=int)
                       if 'label_indices' in train else train.label_index.to_numpy(dtype=int))
    atomic = config.get('evaluation_match') == 'any_atomic_label_v3'
    if not len(training_labels) or np.any((training_labels < 0) | (training_labels >= len(classes))):
        raise ValueError(f'{run}: invalid training class indices')
    benchmark = None
    hierarchy_benchmark = None
    hierarchy_paths = None
    if config.get('benchmark'):
        path = Path(config['benchmark'])
        if not path.is_absolute():
            path = HERE.parents[1] / path
        benchmark = pd.read_csv(path, dtype={'SurveyID': str}, low_memory=False)
        if config['target'] in HIERARCHY_TARGETS and set(HIERARCHY_COLUMNS.values()) <= set(benchmark):
            hierarchy_benchmark = benchmark.loc[benchmark['split'].isin(('train', 'val', *TEST_SPLITS))]
            hierarchy_paths = prediction_hierarchy_paths(hierarchy_benchmark)
    overlap = uses_label_overlap(config['target'])
    metrics = {}
    predictions = {}
    frames = {}
    columns = ['survey_point_id', 'true_label_index', 'true_label', 'predicted_label_index',
               'predicted_label', *(f'predicted_label_{rank}' for rank in range(2, 31))]
    for split in (('test',) if config.get('inference_only') else ('train', 'val', 'test')):
        frame = pd.read_csv(run / f'{split}_predictions.csv',
                            usecols=lambda name: name in columns or name in {'split', 'true_label_indices'},
                            dtype=str, keep_default_na=False)
        missing = set(columns) - set(frame.columns)
        if missing:
            raise ValueError(f'{run}: missing {split} prediction columns: {sorted(missing)}')
        if 'split' not in frame:
            raise ValueError(f'{run}: {split} predictions lack cohort membership')
        if not frame['split'].isin(TEST_SPLITS if split == 'test' else (split,)).all():
            raise ValueError(f'{run}: unexpected cohort membership in {split} predictions')
        if frame.survey_point_id.duplicated().any():
            raise ValueError(f'{run}: duplicate {split} prediction IDs')
        true = frame.true_label_index.to_numpy(dtype=int)
        predicted = frame.predicted_label_index.to_numpy(dtype=int)
        if atomic:
            if 'true_label_indices' not in frame or 'label_indices' not in train:
                raise ValueError(f'{run}: atomic labels require accepted ground-truth indices')
            for raw, text in zip(frame.true_label_indices, frame.true_label):
                values = json.loads(raw)
                if not values or any(not isinstance(i, int) or i < 0 or i >= len(classes) for i in values):
                    raise ValueError(f'{run}: invalid accepted class indices')
                if {class_names[i] for i in values} != set(split_label(text)):
                    raise ValueError(f'{run}: accepted labels disagree with classes.csv')
            checks = [(predicted, frame.predicted_label)]
        else:
            checks = [(true, frame.true_label), (predicted, frame.predicted_label)]
        for indices, labels in checks:
            if np.any((indices < 0) | (indices >= len(classes))):
                raise ValueError(f'{run}: invalid {split} class indices')
            if not np.array_equal(np.asarray(class_names)[indices], labels.astype(str).to_numpy()):
                raise ValueError(f'{run}: {split} labels disagree with classes.csv')
        if split == 'train' and set(frame.survey_point_id) != set(train.survey_point_id):
            raise ValueError(f'{run}: training predictions do not match train_ids.csv')
        frames[split] = frame
    if check_only:
        return []
    test = frames['test']
    for cohort in ('test_strat', 'test_aa'):
        subset = test.loc[test['split'].eq(cohort)]
        if not subset.empty:
            frames[cohort] = subset
    # Native all-years runs also need a pooled 2017+ result for cross-input comparisons.
    if benchmark is not None and 'SurveyDate' in benchmark:
        dates = pd.to_datetime(benchmark.SurveyDate, errors='coerce', format='mixed', utc=True)
        ids = benchmark.loc[dates.dt.year.ge(2017), 'SurveyID']
        frames['test_2017plus'] = test.loc[test.survey_point_id.isin(ids)]
    for split, frame in frames.items():
        metrics[split], predictions[split] = score_predictions(frame, class_names, training_labels, overlap)
        if hierarchy_paths is not None:
            metrics[split].update(hierarchy_metrics(frame, hierarchy_benchmark, config['target'],
                                                  training_labels, class_names, hierarchy_paths))
    # Keep all derived artifacts in the analysis stage.
    destination.mkdir(parents=True, exist_ok=True)
    for split, (true, predicted) in predictions.items():
        if predicted is None:
            matrix = pd.DataFrame(true, index=class_names, columns=class_names)
            matrix.index.name = 'true_label'
            matrix.columns.name = 'predicted_label'
            matrix.to_csv(destination / f'{split}_confusion_matrix.csv')
        else:
            save_confusion_matrix(true, predicted, class_names, destination / f'{split}_confusion_matrix.csv',
                                  allow_label_overlap=overlap)
    for cohort in ('test_strat', 'test_aa', 'test_2017plus'):
        if cohort not in predictions:
            (destination / f'{cohort}_confusion_matrix.csv').unlink(missing_ok=True)
    save_json({'metrics': metrics,
               **inputs,
               'metric_scope': 'ground_truth_classes_in_budgeted_train_and_evaluation_split',
               'metric_class_average': ('accepted_label_fractional_credit' if atomic else 'train_evaluation_class_intersection'),
               'hierarchy_available': hierarchy_paths is not None,
               'prediction_run': str(run)}, destination / 'metrics.json')
    return [{'run': str(run), **inputs, 'split': split, 'model': config.get('embedding_model', config.get('model')),
             'test_type': {'test_strat': 'strat', 'test_aa': 'acc', 'test': 'combined',
                           'test_2017plus': 'combined'}.get(split),
             'test_min_year': 2017 if split == 'test_2017plus' else config.get('test_min_year'),
             'probe': config.get('probe'), 'source': config['source'], 'target': config['target'],
             'budget': config['budget'], 'seed': config['seed'], 'data_variant': config['data_variant'],
             **values} for split, values in metrics.items()]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--cross-input-root', type=Path,
                        help='Cross-input runs (default: cross_input_results beside --results-root)')
    parser.add_argument('--output-dir', type=Path, default=HERE / 'metrics')
    args = parser.parse_args(argv)
    root = args.results_root.resolve()
    cross_root = (args.cross_input_root or root.parent / 'cross_input_results').resolve()
    if args.cross_input_root and not cross_root.is_dir():
        parser.error(f'Cross-input results directory does not exist: {cross_root}')
    roots = [(root, args.output_dir)]
    if cross_root != root and cross_root.exists():
        roots.append((cross_root, args.output_dir / 'cross_input'))
    rows = []
    for source, destination in roots:
        for marker in sorted(source.rglob('selection.json')):
            run = marker.parent
            rows.extend(evaluate_run(run, destination / run.relative_to(source)))
            print(f'Evaluated {run}', flush=True)
    if not rows:
        parser.error(f'No completed prediction runs found under {root} or {cross_root}')
    pd.DataFrame(rows).to_csv(args.output_dir / 'run_metrics.csv', index=False)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
