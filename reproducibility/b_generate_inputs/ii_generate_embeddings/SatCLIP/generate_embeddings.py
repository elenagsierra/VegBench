"""Generate SatCLIP location embeddings for labeled survey points."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[4]
EMBEDDING_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EMBEDDING_ROOT))

from data_variants import add_data_variant_argument  # noqa: E402
from data_variants import embeddings_root  # noqa: E402
import embedding_utils as eu  # noqa: E402

MODEL_ID = "microsoft/SatCLIP-ViT16-L40"
CHECKPOINT_NAME = "satclip-vit16-l40.ckpt"
SATCLIP_EMBEDDING_SIZE = 256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_variant_argument(parser)
    parser.add_argument(
        "--output",
        type=Path,
        help="Output Parquet; defaults under embeddings_<data-variant>/SatCLIP.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Local checkpoint. Downloads the model from Hugging Face when omitted.",
    )
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.output = args.output or (
        embeddings_root(REPO_ROOT, args.data_variant)
        / "SatCLIP"
        / "satclip_embeddings.parquet"
    )
    return args


def load_model(checkpoint: Path | None, device: torch.device) -> torch.nn.Module:
    from satclip.load_lightweight import get_satclip_loc_encoder

    if checkpoint is None:
        checkpoint = Path(
            hf_hub_download(
                MODEL_ID,
                CHECKPOINT_NAME,
                cache_dir=eu.resolve_model_weight_dir(REPO_ROOT),
            )
        )
    else:
        checkpoint = checkpoint.expanduser()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    print(f"Loading SatCLIP checkpoint from {checkpoint}")
    model = get_satclip_loc_encoder(checkpoint, device).to(device)
    model.eval()
    return model


def generate_embeddings(
    surveys: pd.DataFrame,
    model: torch.nn.Module,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    coordinates = torch.as_tensor(
        surveys[["longitude", "latitude"]].to_numpy(copy=True), dtype=torch.float64
    )
    batches = []
    with torch.inference_mode():
        for start in range(0, len(coordinates), batch_size):
            batch = coordinates[start : start + batch_size].to(device)
            batches.append(model(batch).cpu())
    return torch.cat(batches, dim=0)


def main() -> None:
    args = parse_args()
    if args.output.is_file() and not args.overwrite:
        print(f"Output already exists: {args.output}; use --overwrite to replace it")
        return
    surveys = eu.load_surveys(args.data_variant)
    device = eu.resolve_device(args.device)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"Using {device_name}; batch_size={args.batch_size}")
    model = load_model(args.checkpoint, device)
    embeddings = generate_embeddings(surveys, model, device, args.batch_size)
    eu.save_embeddings(
        surveys[eu.DEFAULT_METADATA_COLUMNS],
        embeddings.float(),
        SATCLIP_EMBEDDING_SIZE,
        args.output,
        digits=3,
    )
    print(f"Wrote {len(surveys):,} embeddings to {args.output}")


if __name__ == "__main__":
    main()
