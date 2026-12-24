"""Generate DINOv3 ViT-L/16 embeddings from remote-sensing tiles."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[3]

from data_variants import add_data_variant_argument  # noqa: E402
from data_variants import embeddings_root, imagery_root  # noqa: E402
import embedding_utils as eu  # noqa: E402
from tile_datasets import DinoTileDataset  # noqa: E402


IMAGE_SIZE = 224
EMBEDDING_SIZE = 1024
SOURCES = ("naip", "landsat", "sentinel")
CONFIGS = {
    "DINOv3": {
        "mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225),
        "checkpoint": "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
    },
    "DINOv3_Sat": {
        "mean": (0.430, 0.411, 0.296), "std": (0.213, 0.156, 0.143),
        "checkpoint": "dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth",
    },
}

def parse_args(model_name: str, argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"Generate {model_name} embeddings from imagery tiles.")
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
            "Complete checkpoint filepath. Overrides the model path under "
            "MODEL_WEIGHT_DIR."
        ),
    )
    parser.add_argument("--source", choices=("all", *SOURCES), default="all")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    default_tiles = imagery_root(REPO_ROOT)
    args.tiles_root = args.tiles_root or default_tiles
    args.manifest = args.manifest or default_tiles / "manifest.csv"
    args.output_root = args.output_root or embeddings_root(REPO_ROOT, args.data_variant)
    args.checkpoint = (
        args.checkpoint.expanduser()
        if args.checkpoint is not None
        else eu.resolve_model_weight_dir(REPO_ROOT) / model_name / CONFIGS[model_name]["checkpoint"]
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
    model_name: str,
) -> torch.Tensor:
    if batch_size < 1 or workers < 0:
        raise ValueError("batch-size must be positive and workers must be non-negative")

    dataset = DinoTileDataset(
        [tiles_root / tile for tile in manifest["tile"]],
        source,
        mean=CONFIGS[model_name]["mean"],
        std=CONFIGS[model_name]["std"],
        image_size=IMAGE_SIZE,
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
        for images in tqdm(loader, desc=f"{model_name} {source}"):
            images = images.to(device, dtype=torch.float32, non_blocking=use_cuda)
            batches.append(model(images).cpu())
    return torch.cat(batches, dim=0)


def output_path(output_root: Path, source: str, model_name: str) -> Path:
    return output_root / model_name / source / "embeddings.parquet"


def main(model_name: str, argv=None) -> None:
    args = parse_args(model_name, argv)
    device = eu.resolve_device(args.device)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"Using {device_name}; batch_size={args.batch_size}, workers={args.workers}")
    sources = SOURCES if args.source == "all" else (args.source,)
    pending = [
        source
        for source in sources
        if args.overwrite or not output_path(args.output_root, source, model_name).exists()
    ]
    if not pending:
        print("All requested outputs already exist; use --overwrite to replace them")
        return

    manifests = {
        source: eu.load_manifest(args.manifest, source, args.tiles_root, data_variant=args.data_variant)
        for source in pending
    }
    print(f"Loading {model_name} checkpoint from {args.checkpoint}")
    model = eu.load_dino_model(args.checkpoint, device, IMAGE_SIZE)
    for source in pending:
        output = output_path(args.output_root, source, model_name)
        manifest = manifests[source]
        embeddings = generate_embeddings(
            manifest,
            source,
            model,
            device,
            args.batch_size,
            args.workers,
            args.tiles_root,
            model_name,
        )
        eu.save_embeddings(manifest, embeddings, EMBEDDING_SIZE, output)
        print(f"Wrote {len(manifest):,} embeddings to {output}")

