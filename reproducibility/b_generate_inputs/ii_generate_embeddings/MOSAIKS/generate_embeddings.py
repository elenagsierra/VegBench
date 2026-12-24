"""Generate original MOSAIKS random convolutional features for NAIP tiles."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Do not let an activated Conda environment override Rasterio's bundled
# PROJ/GDAL data when this command is executed by a Slurm worker.
for variable in ("GDAL_DATA", "GDAL_DRIVER_PATH", "PROJ_DATA", "PROJ_LIB"):
    os.environ.pop(variable, None)

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F
from rasterio.windows import Window
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[4]
EMBEDDING_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EMBEDDING_ROOT))

import embedding_utils as eu

from data_variants import (
    add_data_variant_argument,
    embeddings_root,
    imagery_root,
)

# Original-paper defaults from Global-Policy-Lab/mosaiks-paper v1.0:
# code/mosaiks/config.py and code/mosaiks/featurization.py.
MOSAIKS_PATCH_SIZE = 3
MOSAIKS_NUM_FILTERS = 4096
MOSAIKS_CANDIDATE_PATCHES = 100_000
MOSAIKS_ZCA_BIAS = 1e-3
MOSAIKS_FILTER_SEED = 0

NAIP_FILTER_CHIP_SIZE = 224
NAIP_NATIVE_GSD_M = 0.6
NAIP_EMBEDDING_SIZE = 224


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_variant_argument(parser)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--tiles-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument(
        "--naip-native-size",
        type=int,
        default=NAIP_EMBEDDING_SIZE,
        help="Native-resolution centered NAIP crop size; no resizing is applied.",
    )
    parser.add_argument(
        "--filter-bank",
        type=Path,
        help=(
            "Prebuilt empirical filter checkpoint. Defaults to the statewide "
            "NAIP 2018 bank under embeddings_fixed/MOSAIKS for coregistered inputs, "
            "or under --output-root for fixed inputs."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--filter-batch-size", type=int, default=256)
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("SUBMITIT_CPUS_PER_TASK", "8")),
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    default_tiles = imagery_root(REPO_ROOT)
    args.manifest = args.manifest or default_tiles / "manifest.csv"
    args.tiles_root = args.tiles_root or default_tiles
    args.output_root = args.output_root or (
        embeddings_root(REPO_ROOT, args.data_variant) / "MOSAIKS"
    )
    bank_root = (embeddings_root(REPO_ROOT, 'fixed') / 'MOSAIKS'
                 if args.data_variant == 'coregistered' else args.output_root)
    args.filter_bank = args.filter_bank or default_naip_filter_bank(bank_root)
    return args


def default_naip_filter_bank(output_root: Path) -> Path:
    """Return the statewide NAIP filter checkpoint under a MOSAIKS root."""
    return (
        output_root
        / "filter_banks"
        / "naip2018_statewide_survey_excluded_rgb"
        / "filters.pt"
    )


def validate_args(args: argparse.Namespace) -> None:
    if args.naip_native_size <= MOSAIKS_PATCH_SIZE:
        raise ValueError("naip-native-size must exceed the MOSAIKS patch size")
    if args.batch_size < 1 or args.filter_batch_size < 1 or args.workers < 0:
        raise ValueError("batch sizes must be positive and workers non-negative")


def load_rows(args: argparse.Namespace) -> pd.DataFrame:
    """Load every successful canonical NAIP survey tile."""
    manifest = eu.load_manifest(
        args.manifest,
        "naip",
        args.tiles_root,
        data_variant=args.data_variant,
    )
    manifest["tile_path"] = manifest["tile"].map(args.tiles_root.__truediv__)
    return manifest


class TileDataset(Dataset):
    """Read selected bands, preserving native NAIP spatial resolution."""

    def __init__(self, rows: pd.DataFrame, naip_native_size: int) -> None:
        self.rows = rows
        self.naip_native_size = naip_native_size

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[str, torch.Tensor]:
        row = self.rows.iloc[index]
        with rasterio.open(row["tile_path"]) as tile:
            if (
                tile.height < self.naip_native_size
                or tile.width < self.naip_native_size
            ):
                raise ValueError(
                    f"NAIP tile {row['tile_path']} is smaller than "
                    f"{self.naip_native_size} pixels"
                )
            window = centered_window(tile.height, tile.width, self.naip_native_size)
            image = tile.read((1, 2, 3), window=window, out_dtype="float32")
            valid = tile.read_masks((1, 2, 3), window=window) > 0

        image = np.clip(image / 255, 0.0, 1.0)
        image[~valid] = 0.0
        return str(row["survey_point_id"]), torch.from_numpy(
            np.ascontiguousarray(image)
        )


def centered_window(height: int, width: int, size: int) -> Window:
    """Return an integer square window centered within a raster."""
    if size < 1 or height < size or width < size:
        raise ValueError("centered window must be positive and fit within the raster")
    return Window((width - size) // 2, (height - size) // 2, size, size)


def normalize_patches(
    patches: np.ndarray,
    zca_bias: float = MOSAIKS_ZCA_BIAS,
) -> np.ndarray:
    """Apply the empirical-patch normalization released with MOSAIKS v1.0."""
    original_shape = patches.shape
    patches = patches.astype("float64", copy=False).reshape(len(patches), -1)
    patches -= patches.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(patches, axis=1)
    norms[norms < 1e-8] = 1
    patches /= norms[:, None]

    covariance = patches.T @ patches / len(patches)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    inverse_sqrt = np.diag(np.power(eigenvalues + zca_bias, -0.5))
    zca = eigenvectors @ inverse_sqrt @ eigenvectors.T
    # Preserve the released v1.0 implementation, which applies its symmetric
    # inverse-square-root transform twice.
    patches = patches @ zca @ zca.T
    return patches.reshape(original_shape).astype("float32")


def load_filter_bank(path: Path) -> torch.Tensor:
    """Load an empirical convolution filter checkpoint."""
    if not path.is_file():
        raise FileNotFoundError(
            f"MOSAIKS filter bank not found: {path}. Build the statewide "
            "NAIP bank with build_filter_bank.py or pass --filter-bank explicitly."
        )
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    filters = checkpoint["filters"] if isinstance(checkpoint, dict) else checkpoint
    return filters.to(dtype=torch.float32)


@torch.inference_mode()
def encode_batch(
    images: torch.Tensor,
    filters: torch.Tensor,
    filter_batch_size: int,
) -> torch.Tensor:
    """Pool positive and negative responses into 2K MOSAIKS features."""
    num_filters = len(filters)
    features = torch.empty(
        (len(images), num_filters * 2), dtype=torch.float32, device=images.device
    )
    for start in range(0, num_filters, filter_batch_size):
        end = min(start + filter_batch_size, num_filters)
        activations = F.conv2d(images, filters[start:end])
        features[:, start:end] = activations.clamp_min(0).mean(dim=(-2, -1))
        features[:, num_filters + start : num_filters + end] = (
            activations.clamp_max(0).neg_().mean(dim=(-2, -1))
        )
    return features


def output_path(args: argparse.Namespace) -> Path:
    return args.output_root / "naip" / "embeddings.parquet"


def generate(args: argparse.Namespace) -> Path:
    validate_args(args)
    device = eu.resolve_device(args.device)
    rows = load_rows(args)

    output = output_path(args)
    if output.is_file() and not args.overwrite:
        metadata_path = output.with_suffix('.config.json')
        metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
        saved_bank = metadata.get('filter_checkpoint')
        if saved_bank is None or Path(saved_bank).resolve() != args.filter_bank.resolve():
            raise ValueError('Existing MOSAIKS embeddings use a different or unknown filter bank; '
                             'rerun with --overwrite to regenerate them with the selected bank')
        print(f"Output already exists: {output}")
        return output
    output.parent.mkdir(parents=True, exist_ok=True)
    dataset = TileDataset(rows, args.naip_native_size)
    filters = load_filter_bank(args.filter_bank)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    filters = filters.to(device)
    all_features: list[np.ndarray] = []
    for _, images in tqdm(loader, desc="MOSAIKS naip"):
        features = encode_batch(
            images.to(device, non_blocking=True),
            filters,
            args.filter_batch_size,
        )
        all_features.append(features.cpu().numpy())

    feature_array = np.concatenate(all_features)
    eu.save_embeddings(
        rows[["survey_point_id", "alliance_label", "tile"]],
        feature_array,
        feature_array.shape[1],
        output,
        digits=4,
    )
    config = {
        "model": "MOSAIKS",
        "variant": "original_paper_v1_native_naip",
        "reference": "https://github.com/Global-Policy-Lab/mosaiks-paper/tree/v1.0",
        "data_variant": args.data_variant,
        "manifest": str(args.manifest),
        "source": "naip",
        "input_channels": 3,
        "image_size": args.naip_native_size,
        "spatial_preprocessing": "native_center_crop",
        "num_filters": len(filters),
        "features": feature_array.shape[1],
        "kernel_size": filters.shape[-1],
        "filter_distribution": "empirical",
        "filter_source": "statewide_naip_2018_survey_excluded",
        "zca_bias": MOSAIKS_ZCA_BIAS,
        "patch_normalization": "mosaiks-v1-released",
        "bias": 0.0,
        "row_count": len(rows),
        "filter_checkpoint": str(args.filter_bank.resolve()),
    }
    config_path = output.with_suffix(".config.json")
    temporary_config = config_path.with_suffix(".tmp")
    with temporary_config.open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=2, sort_keys=True)
        file.write("\n")
    temporary_config.replace(config_path)
    print(f"Wrote {len(rows):,} {feature_array.shape[1]:,}-D features to {output}")
    return output


def main() -> None:
    generate(parse_args())


if __name__ == "__main__":
    main()
