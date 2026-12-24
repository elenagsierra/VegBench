"""Generate CRISP ResNet50 embeddings from remote-sensing tiles."""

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
from tile_datasets import CrispTileDataset  # noqa: E402

import crisp  # noqa: E402

CRISP_RS_IMG_MEAN = crisp.CRISP_RS_IMG_MEAN
CRISP_RS_IMG_STD = crisp.CRISP_RS_IMG_STD
CRISP_EMBEDDING_SIZE = crisp.CRISP_EMBEDDING_SIZE
CRISP_IMAGE_SIZE = crisp.CRISP_IMAGE_SIZE
MODEL_NAME = "CRISP"


SOURCES = ("naip",)
DEFAULT_CHECKPOINT = (
    eu.resolve_model_weight_dir(REPO_ROOT)
    / "CRISP"
    / "best_crisp_pt_weights.pth"
)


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
        help=(
            "Complete checkpoint filepath. Overrides the CRISP path under "
            "MODEL_WEIGHT_DIR."
        ),
    )
    parser.add_argument("--source", choices=("all", *SOURCES), default="all")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    default_tiles = imagery_root(REPO_ROOT)
    args.tiles_root = args.tiles_root or default_tiles
    args.manifest = args.manifest or default_tiles / "manifest.csv"
    args.output_root = args.output_root or embeddings_root(REPO_ROOT, args.data_variant)
    args.checkpoint = (
        args.checkpoint.expanduser()
        if args.checkpoint is not None
        else DEFAULT_CHECKPOINT
    )
    return args


def generate_embeddings(
    manifest: pd.DataFrame,
    source: str,
    model: torch.nn.Module,
    device: torch.device,
    batch_size: int,
    workers: int,
    tiles_root: Path,
) -> torch.Tensor:
    if batch_size < 1 or workers < 0:
        raise ValueError("batch-size must be positive and workers must be non-negative")

    dataset = CrispTileDataset(
        [tiles_root / tile for tile in manifest["tile"]],
        mean=CRISP_RS_IMG_MEAN,
        std=CRISP_RS_IMG_STD,
        image_size=CRISP_IMAGE_SIZE,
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
        for images in tqdm(loader, desc=f"{MODEL_NAME} {source}"):
            images = images.to(device, dtype=torch.float32, non_blocking=use_cuda)
            batches.append(model(images).cpu())
    return torch.cat(batches, dim=0)


def output_path(output_root: Path, source: str) -> Path:
    return output_root / MODEL_NAME / source / "embeddings.parquet"


def main() -> None:
    args = parse_args()
    device = eu.resolve_device(args.device)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"Using {device_name}; batch_size={args.batch_size}, workers={args.workers}")
    sources = SOURCES if args.source == "all" else (args.source,)
    pending = [
        source
        for source in sources
        if args.overwrite or not output_path(args.output_root, source).exists()
    ]
    if not pending:
        print("All requested outputs already exist; use --overwrite to replace them")
        return

    manifests = {
        source: eu.load_manifest(args.manifest, source, args.tiles_root, data_variant=args.data_variant)
        for source in pending
    }
    print(f"Loading {MODEL_NAME} checkpoint from {args.checkpoint}")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    model = crisp.load_model(args.checkpoint)
    model = model.eval().to(device, dtype=torch.float32)
    for source in pending:
        output = output_path(args.output_root, source)
        manifest = manifests[source]
        embeddings = generate_embeddings(
            manifest,
            source,
            model,
            device,
            args.batch_size,
            args.workers,
            args.tiles_root,
        )
        eu.save_embeddings(
            manifest,
            embeddings,
            CRISP_EMBEDDING_SIZE,
            output,
            digits=3,
        )
        print(f"Wrote {len(manifest):,} embeddings to {output}")


if __name__ == "__main__":
    main()
