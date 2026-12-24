"""Generate fused Deepbiosphere NAIP + Bioclim embeddings."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[4]
EMBEDDING_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EMBEDDING_ROOT))

from data_variants import add_data_variant_argument  # noqa: E402
from data_variants import embeddings_root, imagery_root  # noqa: E402
import embedding_utils as eu  # noqa: E402
from tile_datasets import DeepbiosphereTileDataset  # noqa: E402

import bioclim  # noqa: E402
import deepbiosphere  # noqa: E402


MODEL_NAME = "Deepbiosphere"
SOURCES = ("naip",)
DEFAULT_CONFIG = Path(__file__).with_name("deepbiosphere_model_config.json")
DEFAULT_BIOCLIM_DIR = (
    REPO_ROOT / "reproducibility" / "rasters" / "bioclim_current" / "wc_30s_current"
)
DEFAULT_STATE_BOUNDARY = (
    REPO_ROOT / "reproducibility" / "rasters" / "california.geojson"
)
DEFAULT_CHECKPOINT_NAME = "band_9_joint_tresnet_0001_lr0001_e4.tar"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_variant_argument(parser)
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Tile manifest; defaults to imagery/manifest.csv.",
    )
    parser.add_argument(
        "--tiles-root",
        type=Path,
        help="Tile root; defaults to imagery.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        help="Embedding root; defaults to embeddings_<data-variant>.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Deepbiosphere checkpoint; defaults under MODEL_WEIGHT_DIR.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--bioclim-dir",
        type=Path,
        default=DEFAULT_BIOCLIM_DIR,
        help=(
            "WorldClim TIFF directory; defaults to "
            "reproducibility/rasters/bioclim_current/wc_30s_current."
        ),
    )
    parser.add_argument(
        "--state-boundary",
        type=Path,
        default=DEFAULT_STATE_BOUNDARY,
        help=(
            "California outline used for BioClim z-scores; defaults to "
            "reproducibility/rasters/california.geojson."
        ),
    )
    parser.add_argument("--source", choices=("all", *SOURCES), default="all")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--overwrite-bioclim",
        action="store_true",
        help="Regenerate the BioClim cache from the source rasters.",
    )
    args = parser.parse_args()
    default_tiles = imagery_root(REPO_ROOT)
    args.tiles_root = args.tiles_root or default_tiles
    args.manifest = args.manifest or default_tiles / "manifest.csv"
    args.output_root = args.output_root or embeddings_root(REPO_ROOT, args.data_variant)
    args.checkpoint = (
        args.checkpoint.expanduser()
        if args.checkpoint is not None
        else eu.resolve_model_weight_dir(REPO_ROOT)
        / MODEL_NAME
        / DEFAULT_CHECKPOINT_NAME
    )
    return args


def load_manifest(path: Path, tiles_root: Path, data_variant: str) -> pd.DataFrame:
    return eu.load_manifest(path, 'naip', tiles_root,
                            metadata_columns=('latitude', 'longitude'),
                            data_variant=data_variant)


def generate_embeddings(
    manifest: pd.DataFrame,
    climate: torch.Tensor,
    model: torch.nn.Module,
    device: torch.device,
    batch_size: int,
    workers: int,
    tiles_root: Path,
) -> torch.Tensor:
    
    dataset = DeepbiosphereTileDataset(
        [tiles_root / tile for tile in manifest["tile"]],
        climate,
        mean=deepbiosphere.DEEPBIOSPHERE_IMAGE_MEAN,
        std=deepbiosphere.DEEPBIOSPHERE_IMAGE_STD,
        image_size=deepbiosphere.DEEPBIOSPHERE_IMAGE_SIZE,
        climate_size=deepbiosphere.DEEPBIOSPHERE_CLIMATE_SIZE,
    )
    use_cuda = device.type == "cuda"
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=use_cuda,
    )
    batches = []
    with torch.inference_mode():
        for images, climate_batch in tqdm(loader, desc=f"{MODEL_NAME} naip"):
            images = images.to(
                device,
                dtype=torch.float32,
                non_blocking=use_cuda,
            )
            climate_batch = climate_batch.to(
                device,
                dtype=torch.float32,
                non_blocking=use_cuda,
            )
            batches.append(model((images, climate_batch)).cpu()) # TODO: may be grabbing species not embeddings?
    return torch.cat(batches, dim=0)


def output_path(output_root: Path) -> Path:
    return output_root / MODEL_NAME / "naip" / "embeddings.parquet"


def cache_paths(output_root: Path) -> tuple[Path, Path]:
    cache_root = output_root / MODEL_NAME / "bioclim"
    return cache_root / "bioclim.parquet", cache_root / "bioclim.json"


def main() -> None:
    args = parse_args()
    output = output_path(args.output_root)
    if output.exists() and not args.overwrite:
        print(f"{output} already exists; use --overwrite to replace it")
        return
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if not args.config.is_file():
        raise FileNotFoundError(args.config)

    device = eu.resolve_device(args.device)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"Using {device_name}; batch_size={args.batch_size}, workers={args.workers}")
    manifest = load_manifest(args.manifest, args.tiles_root, args.data_variant)

    cache_parquet, cache_json = cache_paths(args.output_root)
    climate = bioclim.load_or_create_cache(
        manifest,
        args.bioclim_dir,
        args.state_boundary,
        cache_parquet,
        cache_json,
        overwrite=args.overwrite_bioclim,
    )
    print(f"Using Bioclim cache {cache_parquet}")

    print(f"Loading {MODEL_NAME} checkpoint from {args.checkpoint}")
    model = deepbiosphere.load_model(args.checkpoint, args.config)
    model = model.eval().to(device, dtype=torch.float32)
    embeddings = generate_embeddings(
        manifest,
        climate,
        model,
        device,
        args.batch_size,
        args.workers,
        args.tiles_root,
    )
    output_manifest = manifest[["survey_point_id", "alliance_label", "tile"]]
    eu.save_embeddings(
        output_manifest,
        embeddings,
        deepbiosphere.DEEPBIOSPHERE_EMBEDDING_SIZE,
        output,
        digits=4,
    )
    print(f"Wrote {len(manifest):,} embeddings to {output}")


if __name__ == "__main__":
    main()
