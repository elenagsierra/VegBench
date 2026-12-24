"""Paths and mode selection for the release prediction workflow."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCHMARK = REPO_ROOT / 'reproducibility/a_make_benchmark/ii_split/benchmark.csv'
DEFAULT_OUTPUT = REPO_ROOT / 'reproducibility/c_run_prediction/results'
DEFAULT_DATA_VARIANT = 'fixed'


def add_data_variant_argument(parser):
    parser.add_argument('--data-variant', choices=('fixed', 'coregistered'), default=DEFAULT_DATA_VARIANT)


def imagery_root(repo_root=REPO_ROOT, data_variant=DEFAULT_DATA_VARIANT):
    """Resolve a variant's imagery directory, allowing a shared explicit override."""
    return Path(os.environ.get('VEGBENCH_IMAGERY_DIR', str(
        repo_root / 'reproducibility/b_generate_inputs/i_download_imagery' / f'imagery_{data_variant}')))
