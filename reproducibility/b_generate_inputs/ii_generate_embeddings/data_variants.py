"""Shared input and output paths for fixed and survey-date embeddings."""
import os
from pathlib import Path

DATA_VARIANTS = ('coregistered', 'fixed')
FIXED_DATE = '2018-06-15'


def add_data_variant_argument(parser):
    parser.add_argument('--data-variant', choices=DATA_VARIANTS, default='coregistered')


def imagery_root(repo_root):
    return Path(os.environ.get('VEGBENCH_IMAGERY_DIR', str(
        repo_root / 'reproducibility/b_generate_inputs/i_download_imagery/imagery')))


def embeddings_root(repo_root, data_variant):
    root = Path(os.environ.get('VEGBENCH_EMBEDDINGS_DIR', str(
        repo_root / 'reproducibility/b_generate_inputs/ii_generate_embeddings')))
    return root / f'embeddings_{data_variant}'
