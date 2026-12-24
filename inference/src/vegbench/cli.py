"""Console commands for external predictions and representation benchmarking."""

import argparse
from pathlib import Path
import re

from .analysis.compute_metrics import HIERARCHY_TARGETS
from .benchmark import REGIMES
from .core.prediction_utils import TARGET_COLUMNS

PROBES = ('linear', 'mlp', 'random_forest', 'knn', 'nearest_neighbors', 'lightgbm')


def component(value: str) -> str:
    if value in ('.', '..') or not re.fullmatch(r'[A-Za-z0-9_.-]+', value):
        raise argparse.ArgumentTypeError('Use letters, digits, underscores, dots, or hyphens')
    return value


def nonnegative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError('Must be nonnegative')
    return number


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog='vegbench', description=__doc__)
    commands = root.add_subparsers(dest='command', required=True)
    evaluate = commands.add_parser(
        'evaluate', help='Score test predictions or existing prediction runs',
        description='Score per-survey test predictions using benchmark labels and cohorts. '
                    'Your model may use any inputs; provide survey_point_id and predicted_label '
                    'columns, with optional ranked labels. Full-training evaluation needs no run config.')
    inputs = evaluate.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--predictions', type=Path)
    inputs.add_argument('--results-root', type=Path)
    evaluate.add_argument('--benchmark', type=Path)
    evaluate.add_argument('--target', choices=TARGET_COLUMNS, default='alliance')
    evaluate.add_argument('--fill-in-up', action='store_true',
                          help='Derive top-1 ancestor predictions from an alliance prediction CSV')
    evaluate.add_argument('--regime', choices=REGIMES, default='fixed_all_years')
    evaluate.add_argument('--budget', type=float, default=1.0)
    evaluate.add_argument('--seed', type=nonnegative, help='Required for a reduced training budget')
    evaluate.add_argument('--train-ids', type=Path, help='CSV with custom training survey IDs')
    evaluate.add_argument('--model-name', default='custom')
    evaluate.add_argument('--source', default='custom')
    evaluate.add_argument('--output-dir', type=Path, default=Path('vegbench_results/metrics'))
    evaluate.add_argument('--mode', choices=('check', 'run'), default='run')
    embeddings = commands.add_parser(
        'embeddings', help='Train and evaluate probes on saved embeddings',
        description='Train standard probes on existing NPZ or Parquet embeddings from any input data. '
                    'Provide one vector per benchmark survey across train, validation, and test. '
                    'This command selects probes and evaluates predictions; it does not generate embeddings.')
    embeddings.add_argument('--benchmark', type=Path, required=True)
    embeddings.add_argument('--embeddings', type=Path, required=True)
    features = embeddings.add_mutually_exclusive_group()
    features.add_argument('--feature-columns', nargs='+', help='Explicit Parquet feature column names, in order')
    features.add_argument('--feature-prefix', help='Parquet feature prefix followed by digits, e.g. A for A00..A63; default: feature_')
    embeddings.add_argument('--model-name', type=component, default='custom')
    embeddings.add_argument('--source', type=component, default='custom')
    embeddings.add_argument('--targets', choices=TARGET_COLUMNS, nargs='+', default=list(HIERARCHY_TARGETS),
                            help='Default: all eight hierarchy levels, formation_class through association')
    embeddings.add_argument('--probes', choices=PROBES, nargs='+', default=['linear'])
    embeddings.add_argument('--regimes', choices=REGIMES, nargs='+', default=['fixed_all_years'])
    embeddings.add_argument('--budgets', type=float, nargs='+', default=[1.0])
    embeddings.add_argument('--seeds', type=nonnegative, nargs='+', default=[0, 1, 2])
    embeddings.add_argument('--workers', type=int, default=1)
    embeddings.add_argument('--fix-hyperparameters', action='store_true')
    embeddings.add_argument('--csv-only', action='store_true')
    embeddings.add_argument('--overwrite', action='store_true')
    embeddings.add_argument('--output-root', type=Path, default=Path('vegbench_results'))
    embeddings.add_argument('--mode', choices=('plan', 'check', 'run'), default='run')
    return root


def main(argv: list[str] | None = None) -> int:
    command_parser = parser()
    args = command_parser.parse_args(argv)
    try:
        if args.command == 'evaluate':
            from .predictions import evaluate_predictions, evaluate_results
            if args.predictions and args.benchmark is None:
                command_parser.error('--benchmark is required with --predictions')
            if args.results_root:
                # Existing runs carry these settings in their saved config files.
                if (args.benchmark or args.train_ids or args.target != 'alliance'
                        or args.regime != 'fixed_all_years' or args.budget != 1 or args.seed is not None
                        or args.model_name != 'custom' or args.source != 'custom' or args.fill_in_up):
                    command_parser.error('--results-root uses saved run settings; do not supply benchmark/training overrides')
                evaluate_results(args)
            else:
                evaluate_predictions(args)
        else:
            from .embeddings import run_embeddings
            if args.workers < 1:
                command_parser.error('--workers must be positive')
            run_embeddings(args)
    except ImportError as error:
        command_parser.error(f'{error}. Install embedding dependencies with: python3 -m pip install ".[embeddings]"')
    except (ValueError, OSError, KeyError) as error:
        command_parser.error(str(error))
    return 0
