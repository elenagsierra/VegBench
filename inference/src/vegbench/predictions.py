"""Evaluate test predictions with the research pipeline's numerical scorer."""

from copy import copy
import json
import re
from pathlib import Path

import pandas as pd

from .analysis import compute_metrics as scoring
from .benchmark import checksum, load_benchmark, select_regime, training_rows, validate_ids
from .core.multilabel_utils import training_label_indices, uses_label_overlap
from .core.prediction_utils import load_splits, save_json


def normalize_predictions(path: Path, benchmark: pd.DataFrame, splits,
                          train: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    supplied = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {'survey_point_id', 'predicted_label'} <= set(supplied):
        raise ValueError('Predictions require survey_point_id and predicted_label columns')
    supplied['survey_point_id'] = validate_ids(supplied.survey_point_id, 'Predictions')
    if not set(supplied.survey_point_id) <= set(benchmark.SurveyID):
        raise ValueError('Predictions contain IDs absent from the benchmark')
    expected = set(splits.test.survey_point_id)
    missing = expected - set(supplied.survey_point_id)
    if missing:
        raise ValueError(f'Missing test predictions for {len(missing)} surveys; first: {sorted(missing)[0]}')
    supplied = supplied.loc[supplied.survey_point_id.isin(expected)].copy()
    ranks = {1: 'predicted_label'}
    for column in supplied:
        if column.startswith('predicted_label_') and column != 'predicted_label_index':
            match = re.fullmatch(r'predicted_label_(\d+)', column)
            if match is None or not 2 <= int(match[1]) <= 30:
                raise ValueError(f'Invalid ranked label column: {column}')
            ranks[int(match[1])] = column
    if sorted(ranks) != list(range(1, max(ranks) + 1)):
        raise ValueError('Ranked label columns must be consecutive, starting with predicted_label')
    ranks = dict(sorted(ranks.items()))
    vocabulary = set(splits.class_names)
    required = min(max(ranks), len(training_label_indices(train)))
    for values in supplied[list(ranks.values())].itertuples(index=False, name=None):
        present = [value for value in values if value != '']
        if (len(present) < required or len(present) != len(set(present))
                or any(value != '' for value in values[len(present):])):
            raise ValueError('Ranked predictions must be distinct, complete to the supplied depth, and only blank at the end')
        if not set(present) <= vocabulary:
            raise ValueError('Predicted labels must match the benchmark target vocabulary')
    columns = ['survey_point_id', 'split', 'label', 'label_index']
    if 'label_indices' in splits.test:
        columns.append('label_indices')
    rows = splits.test[columns].rename(columns={'label': 'true_label', 'label_index': 'true_label_index'}).copy()
    # User-supplied truth, split, and index columns are deliberately not imported.
    frame = rows.merge(supplied[['survey_point_id', *ranks.values()]],
                       on='survey_point_id', validate='one_to_one', sort=False)
    indices = {name: index for index, name in enumerate(splits.class_names)}
    frame['predicted_label_index'] = frame.predicted_label.map(indices).astype(int)
    if 'label_indices' in rows:
        frame['true_label_indices'] = [json.dumps(list(values)) for values in frame.label_indices]
    for rank in range(2, 31):
        if f'predicted_label_{rank}' not in frame:
            frame[f'predicted_label_{rank}'] = ''
    return frame, max(ranks)


def evaluate_predictions(args) -> list[dict]:
    if args.budget < 1 and args.seed is None:
        raise ValueError('--seed is required with a reduced --budget')
    if args.fill_in_up and args.target != 'alliance':
        raise ValueError('--fill-in-up requires --target alliance')
    benchmark = load_benchmark(args.benchmark)
    cohort = select_regime(benchmark, args.regime)
    splits = load_splits(cohort, args.target)
    train = training_rows(splits.train, args.budget, args.seed if args.seed is not None else 0, args.train_ids)
    frame, depth = normalize_predictions(args.predictions, benchmark, splits, train)
    rollups = ancestor_predictions(args, cohort, train, frame) if args.fill_in_up else []
    if args.mode == 'check':
        print(f'Checked {len(frame)} test predictions for {args.target} ({args.regime}); '
              f'{len(rollups)} ancestor levels')
        return []
    rows = score_frames(args, cohort, splits, train, frame, depth)
    for options, parent_splits, parent_train, parent_frame in rollups:
        rows.extend(score_frames(options, cohort, parent_splits, parent_train, parent_frame, 1,
                                 analysis='alliance_rollup', source_rows=len(frame)))
        parent_frame.to_csv(options.output_dir / 'test_predictions.csv', index=False)
    pd.DataFrame(rows).to_csv(args.output_dir / 'run_metrics.csv', index=False)
    return rows


def ancestor_predictions(args, cohort, train, frame):
    """Map the top alliance to ancestors using the scorer's training-preferred modal paths."""
    paths = scoring.prediction_hierarchy_paths(cohort)['alliance']
    predicted_paths = frame.predicted_label.map(paths)
    result = []
    for index, target in enumerate(scoring.HIERARCHY_TARGETS[:scoring.HIERARCHY_TARGETS.index('alliance')]):
        predicted = predicted_paths.map(lambda path: path[index] if isinstance(path, tuple) else None)
        if predicted.isna().any():
            missing = sorted(frame.loc[predicted.isna(), 'predicted_label'].unique())
            raise ValueError(f'Cannot fill in {target}: no parent for predicted alliance(s): {missing}')
        parent_splits = load_splits(cohort, target)
        parent_train = parent_splits.train.loc[parent_splits.train.survey_point_id.isin(train.survey_point_id)].copy()
        parent = parent_splits.test[['survey_point_id', 'split', 'label', 'label_index']].rename(
            columns={'label': 'true_label', 'label_index': 'true_label_index'})
        predictions = frame[['survey_point_id']].assign(predicted_label=predicted.to_numpy())
        parent = parent.merge(predictions, on='survey_point_id', validate='one_to_one')
        vocabulary = {label: i for i, label in enumerate(parent_splits.class_names)}
        if not set(parent.predicted_label) <= set(vocabulary):
            raise ValueError(f'Filled-in {target} labels are absent from the benchmark vocabulary')
        parent['predicted_label_index'] = parent.predicted_label.map(vocabulary).astype(int)
        for rank in range(2, 31):
            parent[f'predicted_label_{rank}'] = ''
        options = copy(args)
        options.target = target
        options.output_dir = args.output_dir / 'filled_in' / target
        result.append((options, parent_splits, parent_train, parent))
    return result


def score_frames(args, cohort, splits, train, frame, depth, *, analysis='direct', source_rows=None):
    """Score one target with shared metrics and retain cohort/protocol provenance."""
    training_labels = training_label_indices(train)
    hierarchy = (args.target in scoring.HIERARCHY_TARGETS
                 and set(scoring.HIERARCHY_COLUMNS.values()) <= set(cohort))
    paths = scoring.prediction_hierarchy_paths(cohort) if hierarchy else None
    frames = {'test': frame}
    for name in ('test_strat', 'test_aa'):
        subset = frame.loc[frame['split'].eq(name)]
        if not subset.empty:
            frames[name] = subset
    metrics = {}
    matrices = {}
    for name, subset in frames.items():
        values, matrix = scoring.score_predictions(
            subset, splits.class_names, training_labels, uses_label_overlap(args.target))
        for rank in (5, 10, 30):
            if analysis == 'alliance_rollup' or depth < min(rank, len(training_labels)):
                values.pop(f'top_{rank}_accuracy', None)
        if hierarchy:
            values.update(scoring.hierarchy_metrics(
                subset, cohort, args.target, training_labels, splits.class_names, paths))
        metrics[name], matrices[name] = values, matrix
    destination = args.output_dir
    destination.mkdir(parents=True, exist_ok=True)
    for name in ('test_strat', 'test_aa'):
        if name not in matrices:
            (destination / f'{name}_confusion_matrix.csv').unlink(missing_ok=True)
    for name, (truth, predicted) in matrices.items():
        path = destination / f'{name}_confusion_matrix.csv'
        if predicted is None:
            table = pd.DataFrame(truth, index=splits.class_names, columns=splits.class_names)
            table.index.name, table.columns.name = 'true_label', 'predicted_label'
            table.to_csv(path)
        else:
            scoring.save_confusion_matrix(truth, predicted, splits.class_names, path,
                                          allow_label_overlap=uses_label_overlap(args.target))
    provenance = {
        'benchmark': str(args.benchmark.resolve()), 'benchmark_sha256': checksum(args.benchmark),
        'predictions': str(args.predictions.resolve()), 'predictions_sha256': checksum(args.predictions),
        'analysis': analysis, 'derived_from_target': 'alliance' if analysis == 'alliance_rollup' else None,
        'source_prediction_rows': len(frame) if source_rows is None else source_rows,
        'benchmark_test_rows': len(splits.test), 'scored_test_rows': len(frame),
        'ancestor_mapping': 'training_preferred_modal_path' if analysis == 'alliance_rollup' else None,
        'filled_in_targets': list(scoring.HIERARCHY_TARGETS[:6]) if args.fill_in_up and analysis == 'direct' else [],
        'target': args.target, 'regime': args.regime, 'budget': len(train) / len(splits.train),
        'seed': args.seed, 'model': args.model_name, 'source': args.source,
        'training_protocol': 'custom' if args.train_ids else 'benchmark',
        'train_ids': train.survey_point_id.tolist(), 'ranking_depth': depth,
    }
    save_json({'metrics': metrics, 'hierarchy_available': hierarchy,
               'metric_scope': 'ground_truth_classes_in_budgeted_train_and_evaluation_split',
               'provenance': provenance}, destination / 'metrics.json')
    rows = [{
        'run': str(args.predictions.resolve()), 'split': name,
        'test_type': {'test': 'combined', 'test_strat': 'strat', 'test_aa': 'acc'}[name],
        'model': args.model_name, 'source': args.source, 'target': args.target, 'analysis': analysis,
        'regime': args.regime, 'data_variant': 'coregistered' if args.regime == 'coregistered_s2' else 'fixed',
        'budget': provenance['budget'], 'seed': args.seed, **values,
    } for name, values in metrics.items()]
    pd.DataFrame(rows).to_csv(destination / 'run_metrics.csv', index=False)
    print(f'Wrote test metrics to {destination}')
    return rows


def evaluate_results(args) -> list[dict]:
    root = args.results_root.resolve()
    runs = sorted(marker.parent for marker in root.rglob('selection.json'))
    if not runs:
        raise ValueError(f'No completed prediction runs found under {root}')
    rows = []
    for run in runs:
        rows.extend(scoring.evaluate_run(run, args.output_dir / run.relative_to(root),
                                         check_only=args.mode == 'check'))
    if args.mode != 'check':
        pd.DataFrame(rows).to_csv(args.output_dir / 'run_metrics.csv', index=False)
    print(f'{"Checked" if args.mode == "check" else "Evaluated"} {len(runs)} prediction runs')
    return rows
