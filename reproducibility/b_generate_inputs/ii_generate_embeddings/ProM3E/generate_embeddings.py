"""Generate TaxaBind-Sat and ProM3E-Sat embeddings from Sentinel-2 tiles."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[4]
EMBEDDING_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EMBEDDING_ROOT))

import embedding_utils as eu
from tile_datasets import TaxaBindSentinelDataset

from data_variants import (
    add_data_variant_argument,
    embeddings_root,
    imagery_root,
)

TAXABIND_MODEL_NAME = "TaxaBind_Sat"
PROM3E_MODEL_NAME = "ProM3E_Sat"
TAXABIND_MODEL_ID = "MVRL/ecosat"
PROM3E_MODEL_ID = "MVRL/ProM3E"
TAXABIND_EMBEDDING_SIZE = 512
PROM3E_EMBEDDING_SIZE = 7_168
SOURCE = "sentinel"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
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
        "--taxabind-model",
        default=TAXABIND_MODEL_ID,
        help="Hugging Face model ID or local satellite encoder directory.",
    )
    parser.add_argument(
        "--prom3e-model",
        default=PROM3E_MODEL_ID,
        help="Hugging Face model ID or local ProM3E directory.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help=(
            "Hugging Face cache; defaults to MODEL_WEIGHT_DIR or "
            "reproducibility/model_weights/."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    default_tiles = imagery_root(REPO_ROOT)
    args.tiles_root = args.tiles_root or default_tiles
    args.manifest = args.manifest or default_tiles / "manifest.csv"
    args.output_root = args.output_root or embeddings_root(REPO_ROOT, args.data_variant)
    args.cache_dir = args.cache_dir or eu.resolve_model_weight_dir(REPO_ROOT)
    return args


def prom3e_hidden_representation(
    model: torch.nn.Module, taxabind_embeddings: torch.Tensor
) -> torch.Tensor:
    """Run satellite-only ProM3E and flatten all hidden tokens."""
    modalities = taxabind_embeddings.new_zeros((len(taxabind_embeddings), 6, 512))
    modalities[:, 1] = F.normalize(taxabind_embeddings, dim=-1)
    _, _, _, hidden = model.forward_inference(
        modalities,
        modality_mask=[1],
        n_samples=1,
    )
    return hidden.flatten(1)


def generate_embeddings(
    manifest: pd.DataFrame,
    taxabind_model: torch.nn.Module,
    prom3e_model: torch.nn.Module,
    device: torch.device,
    batch_size: int,
    workers: int,
    tiles_root: Path,
) -> tuple[torch.Tensor, torch.Tensor]:
    if batch_size < 1 or workers < 0:
        raise ValueError("batch-size must be positive and workers must be non-negative")

    dataset = TaxaBindSentinelDataset(
        manifest.to_dict(orient="records"),
        tiles_root,
    )
    use_cuda = device.type == "cuda"
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=use_cuda,
    )
    taxabind_batches = []
    prom3e_batches = []
    with torch.inference_mode():
        for images in tqdm(loader, desc="TaxaBind-Sat / ProM3E-Sat"):
            images = images.to(device, dtype=torch.float32, non_blocking=use_cuda)
            taxabind = taxabind_model(pixel_values=images).image_embeds.float()
            taxabind_batches.append(taxabind.cpu())
            prom3e_batches.append(
                prom3e_hidden_representation(prom3e_model, taxabind).cpu()
            )
    return torch.cat(taxabind_batches), torch.cat(prom3e_batches)


def output_path(output_root: Path, model_name: str) -> Path:
    return output_root / model_name / SOURCE / "embeddings.parquet"


def load_models(
    taxabind_model_id: str,
    prom3e_model_id: str,
    cache_dir: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, torch.nn.Module]:
    from rshf.prom3e import ProM3E
    from transformers import CLIPVisionModelWithProjection

    print(f"Loading TaxaBind satellite encoder from {taxabind_model_id}")
    taxabind = CLIPVisionModelWithProjection.from_pretrained(
        taxabind_model_id,
        cache_dir=cache_dir,
    )
    print(f"Loading ProM3E from {prom3e_model_id}")
    prom3e = ProM3E.from_pretrained(prom3e_model_id, cache_dir=cache_dir)
    return taxabind.eval().to(device), prom3e.eval().to(device)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    device = eu.resolve_device(args.device)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"Using {device_name}; batch_size={args.batch_size}, workers={args.workers}")

    outputs = {
        TAXABIND_MODEL_NAME: output_path(args.output_root, TAXABIND_MODEL_NAME),
        PROM3E_MODEL_NAME: output_path(args.output_root, PROM3E_MODEL_NAME),
    }
    pending = {
        name: path
        for name, path in outputs.items()
        if args.overwrite or not path.exists()
    }
    if not pending:
        print("Both outputs already exist; use --overwrite to replace them")
        return

    manifest = eu.load_manifest(
        args.manifest,
        SOURCE,
        args.tiles_root,
        metadata_columns=("sentinel_bands",),
        data_variant=args.data_variant,
    )
    taxabind_model, prom3e_model = load_models(
        args.taxabind_model,
        args.prom3e_model,
        args.cache_dir,
        device,
    )
    taxabind, prom3e = generate_embeddings(
        manifest,
        taxabind_model,
        prom3e_model,
        device,
        args.batch_size,
        args.workers,
        args.tiles_root,
    )

    output_manifest = manifest[["survey_point_id", "alliance_label", "tile"]]
    embeddings = {
        TAXABIND_MODEL_NAME: (taxabind, TAXABIND_EMBEDDING_SIZE),
        PROM3E_MODEL_NAME: (prom3e, PROM3E_EMBEDDING_SIZE),
    }
    for name, output in pending.items():
        values, dimensions = embeddings[name]
        eu.save_embeddings(output_manifest, values, dimensions, output)
        print(f"Wrote {len(manifest):,} {name} embeddings to {output}")


if __name__ == "__main__":
    main()
