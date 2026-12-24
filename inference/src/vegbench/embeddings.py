"""Train the existing benchmark probes on user-supplied numeric embeddings."""

from argparse import Namespace
from itertools import product
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .benchmark import ALIASES, checksum, load_benchmark, select_regime, validate_ids
from .core.prediction_utils import TARGET_COLUMNS, load_splits, save_json, select_training_budget


def load_embeddings(path: Path, columns: list[str] | None = None, *, prefix: str | None = None):
    from .core.probe_embeddings.probing_utils import LoadedFeatures

    if columns is not None and prefix is not None:
        raise ValueError('Use either --feature-columns or --feature-prefix')
    if path.suffix.lower() == '.npz':
        if columns is not None or prefix is not None:
            raise ValueError('--feature-columns and --feature-prefix apply only to Parquet inputs')
        with np.load(path, allow_pickle=False) as archive:
            if not {'survey_point_id', 'embeddings'} <= set(archive.files):
                raise ValueError('NPZ requires survey_point_id and embeddings arrays')
            ids, values = archive['survey_point_id'], archive['embeddings']
        if ids.ndim != 1 or ids.dtype.kind not in 'US':
            raise ValueError('NPZ survey_point_id must be a one-dimensional string array')
        if ids.dtype.kind == 'S':
            ids = np.char.decode(ids, 'utf-8')
        if values.ndim != 2 or values.shape[0] != len(ids) or values.dtype.kind not in 'iuf':
            raise ValueError('NPZ embeddings must be a numeric N x D array matching survey IDs')
        columns = [f'feature_{index}' for index in range(values.shape[1])]
        frame = pd.DataFrame(values, columns=columns)
        frame.insert(0, 'survey_point_id', ids)
    elif path.suffix.lower() == '.parquet':
        frame = pd.read_parquet(path)
        if columns is None:
            selected_prefix = 'feature_' if prefix is None else prefix
            if not selected_prefix:
                raise ValueError('--feature-prefix must not be empty')
            pattern = re.compile(re.escape(selected_prefix) + r'(\d+)')
            columns = sorted((name for name in frame if pattern.fullmatch(name)),
                             key=lambda name: int(pattern.fullmatch(name)[1]))
    else:
        raise ValueError('Embeddings must be a .parquet or .npz file')
    if 'survey_point_id' not in frame:
        raise ValueError('Embedding table requires survey_point_id')
    frame['survey_point_id'] = validate_ids(frame.survey_point_id, 'Embeddings')
    if not columns or len(set(columns)) != len(columns) or not set(columns) <= set(frame):
        raise ValueError('Select nonempty, unique feature columns; use feature_0, feature_1, ... '
                         'or specify --feature-prefix / --feature-columns')
    reserved = {'SurveyID', 'survey_point_id', 'split', 'label', 'label_index', 'label_indices',
                'true_label', 'true_label_index', 'true_label_indices', 'true_class_in_train',
                *TARGET_COLUMNS.values(), *ALIASES}
    if set(columns) & reserved:
        raise ValueError('Survey IDs, labels, and split metadata cannot be embedding features')
    for column in columns:
        if not pd.api.types.is_numeric_dtype(frame[column]) or pd.api.types.is_complex_dtype(frame[column]):
            raise ValueError(f'Embedding feature {column!r} must be numeric')
    with np.errstate(over='ignore', invalid='ignore'):
        values = frame[columns].to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError('Embeddings must be finite numeric values representable as float32')
    frame = pd.DataFrame(values, columns=columns).assign(survey_point_id=frame.survey_point_id.to_numpy())
    return LoadedFeatures(frame, columns, columns, [], False, (path.resolve(),), ('user',), (len(columns),))


def run_embeddings(args) -> None:
    from .analysis.compute_metrics import main as analyze
    from .core.multilabel_utils import training_label_indices
    from .core.probe_embeddings.classifiers import hyperparameter_candidates
    from .core.probe_embeddings.probing_utils import EmbeddingConfig, FeatureSpec, result_directory
    from .core.probe_embeddings.train import train

    if any(regime != 'fixed_all_years' for regime in args.regimes) and args.budgets != [1.0]:
        raise ValueError('Temporal regimes use budget 1; run other budgets separately')
    variants = {'coregistered' if regime == 'coregistered_s2' else 'fixed' for regime in args.regimes}
    if len(variants) > 1:
        raise ValueError('Supply fixed and coregistered embedding files in separate invocations')
    benchmark = load_benchmark(args.benchmark)
    digest = checksum(args.benchmark)
    root = args.output_root.resolve()
    cohorts = {regime: select_regime(benchmark, regime) for regime in args.regimes}
    jobs = []
    paths = set()
    for regime, target, probe, budget, seed in product(
            args.regimes, args.targets, args.probes, args.budgets, args.seeds):
        splits = load_splits(cohorts[regime], target)
        selected = select_training_budget(splits.train, budget, seed)
        if len(training_label_indices(selected)) < 2:
            raise ValueError(f'{regime}/{target}/budget={budget}/seed={seed}: fewer than two training classes')
        if not hyperparameter_candidates(probe, len(selected), args.fix_hyperparameters):
            raise ValueError(f'No valid {probe} settings for {len(selected)} training rows')
        snapshot = root / 'benchmarks' / digest / regime / 'benchmark.csv'
        options = Namespace(
            benchmark=snapshot, embedding_model=args.model_name, source=args.source,
            probe=probe, target=target, budget=budget, seed=seed, workers=args.workers,
            data_variant=next(iter(variants)), fix_hyperparameters=args.fix_hyperparameters,
            csv_only=args.csv_only, output_root=root / 'predictions',
        )
        output = result_directory(options.output_root, args.model_name, snapshot,
                                  args.source, probe, target, budget, seed)
        if output in paths:
            raise ValueError('Experiment choices produce duplicate output paths (including rounded budgets)')
        paths.add(output)
        if args.mode == 'run' and output.exists() and not args.overwrite:
            raise ValueError(f'Output already exists: {output}; use --overwrite or a new --output-root')
        jobs.append((regime, options, splits, output))
    print(f'Planned {len(jobs)} probe runs across {len(cohorts)} cohort(s)')
    if args.mode == 'plan':
        for regime, options, _, output in jobs:
            print(f'{regime}: {options.target}/{options.probe}, budget={options.budget}, seed={options.seed} -> {output}')
        return
    loaded = load_embeddings(args.embeddings, args.feature_columns, prefix=args.feature_prefix)
    actual = set(loaded.frame.survey_point_id)
    unknown = actual - set(benchmark.SurveyID)
    if unknown:
        raise ValueError(f'Embeddings contain {len(unknown)} IDs absent from the benchmark')
    required = set().union(*(set(cohort.SurveyID) for cohort in cohorts.values()))
    missing = required - actual
    if missing:
        raise ValueError(f'Missing embeddings for {len(missing)} cohort surveys; first: {sorted(missing)[0]}')
    print(f'Checked {len(required)} cohort surveys, {len(loaded.columns)} features; {len(actual - required)} other benchmark rows ignored')
    if args.mode == 'check':
        return
    embedding_digest = checksum(args.embeddings)
    embedding = EmbeddingConfig(
        name=args.model_name, display_name=args.model_name, config_path=args.embeddings.resolve(),
        repo_root=Path.cwd(), sources={args.source: str(args.embeddings.resolve())},
        default_source=args.source, features=FeatureSpec(explicit_columns=tuple(loaded.columns)),
        required_values={},
    )
    for regime, options, splits, output in jobs:
        options.benchmark.parent.mkdir(parents=True, exist_ok=True)
        cohorts[regime].to_csv(options.benchmark, index=False)
        train(options, embedding=embedding, loaded=loaded, splits=splits)
        # Add public-input provenance to the research runner's normal run artifacts.
        config_path = output / 'config.json'
        config = json.loads(config_path.read_text())
        config.update(regime=regime, original_benchmark=str(args.benchmark.resolve()),
                      benchmark_sha256=digest, embeddings_sha256=embedding_digest)
        save_json(config, config_path)
    analyze(['--results-root', str(root / 'predictions'), '--output-dir', str(root / 'metrics')])
