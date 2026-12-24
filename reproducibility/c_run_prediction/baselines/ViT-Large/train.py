"""Fine-tune an ImageNet-pretrained ViT-L/16 on one VegBench experiment."""

from __future__ import annotations

import argparse
import os
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from dotenv import load_dotenv
from filelock import FileLock
from torch.utils.data import DataLoader
from torchvision.models import ViT_L_16_Weights, vit_l_16


REPO_ROOT = Path(__file__).resolve().parents[4]
PREDICTION_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PREDICTION_ROOT))

from checkpoint_utils import (atomic_path, fingerprint, load_image_progress,
                              save_image_progress, random_state, restore_random_state)

from paths import add_data_variant_argument  # noqa: E402
from paths import imagery_root  # noqa: E402
from imagery_utils import IMAGERY, TileDataset, attach_tiles  # noqa: E402
from imagery_utils import dataset_band_names, read_tile_manifest  # noqa: E402
from multilabel_utils import evaluation_match, uses_label_overlap  # noqa: E402
from prediction_utils import TARGET_COLUMNS  # noqa: E402
from prediction_utils import load_splits  # noqa: E402
from prediction_utils import save_classes, finish_prediction_run, PREDICTION_TOP_K  # noqa: E402
from prediction_utils import save_json, save_predictions  # noqa: E402
from prediction_utils import save_training_ids, validation_metrics
from multilabel_utils import label_sets, training_label_indices, positive_targets, acceptable_metrics
from prediction_utils import select_training_budget  # noqa: E402


DEFAULT_BENCHMARK = REPO_ROOT / 'reproducibility/a_make_benchmark/ii_split/benchmark.csv'
DEFAULT_OUTPUT = REPO_ROOT / "reproducibility/c_run_prediction/results" / "ViT-Large"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_variant_argument(parser)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--tiles-root", type=Path)
    parser.add_argument("--csv-only", action="store_true", help="Save predictions and metadata without model files")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source", choices=IMAGERY, default="naip")
    parser.add_argument("--target", choices=TARGET_COLUMNS, default="alliance")
    bands = parser.add_mutually_exclusive_group()
    bands.add_argument("--all-bands", action="store_true")
    bands.add_argument(
        "--rgb-only", dest="all_bands", action="store_false", default=False,
        help="Use only red, green, and blue channels (default).",
    )
    parser.add_argument(
        "--resize",
        action="store_true",
        help="Resize to 242 pixels before the 224-pixel center crop.",
    )
    parser.add_argument("--budget", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument(
        "--scheduler",
        choices=("constant", "cosine"),
        default="constant",
        help="Learning-rate schedule (default: constant).",
    )
    parser.add_argument(
        "--min-learning-rate",
        type=float,
        default=0.0,
        help="Final learning rate for the cosine schedule.",
    )
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument(
        "--run-tag",
        help="Optional output subdirectory for this run.",
    )
    parser.add_argument(
        "--workers", type=int, default=int(os.environ.get("SUBMITIT_CPUS_PER_TASK", 8))
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Start from ImageNet weights (default: true).",
    )
    args = parser.parse_args()
    default_tiles = imagery_root(REPO_ROOT, args.data_variant)
    args.manifest = args.manifest or default_tiles / "manifest.csv"
    args.tiles_root = args.tiles_root or default_tiles
    return args


def validate_args(args: argparse.Namespace) -> None:
    if not 0 < args.budget <= 1:
        raise ValueError("budget must be in the interval (0, 1]")
    if args.epochs < 1 or args.patience < 1:
        raise ValueError("epochs and patience must be positive")
    if args.batch_size < 1 or args.workers < 0:
        raise ValueError("batch-size must be positive and workers non-negative")
    if args.learning_rate <= 0 or args.weight_decay < 0:
        raise ValueError("learning-rate must be positive and weight-decay non-negative")
    if not 0 <= args.min_learning_rate <= args.learning_rate:
        raise ValueError("min-learning-rate must be between 0 and learning-rate")
    if args.scheduler == "constant" and args.min_learning_rate != 0:
        raise ValueError("min-learning-rate is only used with the cosine scheduler")
    if args.scheduler == "cosine" and args.min_learning_rate == args.learning_rate:
        raise ValueError("min-learning-rate must be below learning-rate for cosine")
    if not 0 <= args.label_smoothing < 1:
        raise ValueError("label-smoothing must be in the interval [0, 1)")
    if args.run_tag and re.fullmatch(r"[A-Za-z0-9_.-]+", args.run_tag) is None:
        raise ValueError(
            "run-tag may contain only letters, numbers, dot, dash, and underscore"
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(name)


def build_model(num_classes: int, input_channels: int, pretrained: bool) -> nn.Module:
    weights = ViT_L_16_Weights.DEFAULT if pretrained else None
    if pretrained:
        checkpoint_directory = Path(torch.hub.get_dir()) / "checkpoints"
        checkpoint_directory.mkdir(parents=True, exist_ok=True)
        lock = FileLock(checkpoint_directory / ".vit_l_16_imagenet.lock")
        with lock:
            model = vit_l_16(weights=weights)
    else:
        model = vit_l_16(weights=None)
    if input_channels > 3:
        original = model.conv_proj
        replacement = nn.Conv2d(
            input_channels,
            original.out_channels,
            kernel_size=original.kernel_size,
            stride=original.stride,
            padding=original.padding,
            bias=original.bias is not None,
        )
        with torch.no_grad():
            replacement.weight[:, :3] = original.weight
            mean_rgb_weight = original.weight.mean(dim=1, keepdim=True)
            replacement.weight[:, 3:] = mean_rgb_weight.repeat(
                1, input_channels - 3, 1, 1
            )
            if original.bias is not None:
                replacement.bias.copy_(original.bias)
        model.conv_proj = replacement

    in_features = model.heads.head.in_features
    model.heads.head = nn.Linear(in_features, num_classes)
    nn.init.zeros_(model.heads.head.weight)
    nn.init.zeros_(model.heads.head.bias)
    return model


def make_loader(
    rows: pd.DataFrame,
    args: argparse.Namespace,
    training: bool,
    device: torch.device,
) -> DataLoader:
    generator = torch.Generator().manual_seed(args.seed)
    return DataLoader(
        TileDataset(
            rows,
            args.source,
            args.all_bands,
            training,
            resize_size=242 if args.resize else None,
            band_names=getattr(args, "input_band_names", None),
            class_count=getattr(args, "class_count", None),
        ),
        batch_size=args.batch_size,
        shuffle=training,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=False,
        generator=generator,
    )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    collect_probabilities: bool = False,
    metric_training_labels: np.ndarray | None = None,
):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    loss_count = 0
    probability_batches = []
    eligible_labels = (None if metric_training_labels is None else
                       torch.as_tensor(metric_training_labels, device=device).unique())
    y_true: list[int] = []
    y_pred: list[int] = []
    confidence: list[float] = []

    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = loss_function(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

            if labels.ndim == 2:
                probabilities = logits.sigmoid()
                probabilities = probabilities / probabilities.sum(dim=1, keepdim=True)
            else:
                probabilities = logits.softmax(dim=1)
            batch_confidence, predictions = probabilities.max(dim=1)
            if eligible_labels is None:
                total_loss += loss.item() * len(labels)
                loss_count += len(labels)
            else:
                eligible = (labels[:, eligible_labels].bool().any(dim=1) if labels.ndim == 2
                            else torch.isin(labels, eligible_labels))
                count = int(eligible.sum().item())
                if count:
                    total_loss += loss_function(logits[eligible], labels[eligible]).item() * count
                    loss_count += count
            if collect_probabilities:
                probability_batches.append(probabilities.detach().cpu().numpy())
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(predictions.cpu().tolist())
            confidence.extend(batch_confidence.cpu().tolist())

    result = (
        total_loss / loss_count if loss_count else None,
        np.asarray(y_true),
        np.asarray(y_pred),
        np.asarray(confidence),
    )
    return (*result, np.concatenate(probability_batches)) if collect_probabilities else result


def output_directory(args: argparse.Namespace) -> Path:
    benchmark_name = args.benchmark.parent.name
    band_name = "all_bands" if args.all_bands else "rgb"
    if args.resize:
        band_name += "_resized"
    budget_name = f"budget_{round(args.budget * 100):03d}"
    output = (
        args.output_root
        / benchmark_name
        / args.source
        / band_name
        / args.target
        / budget_name
        / f"seed_{args.seed}"
    )
    return output / args.run_tag if args.run_tag else output


def experiment_config(
    args: argparse.Namespace,
    target_column: str,
    class_count: int,
    train_size: int,
    input_channels: int,
) -> dict:
    return {
        "prediction_top_k": PREDICTION_TOP_K,
        "csv_only": args.csv_only,
        "model": "ViT-L/16",
        "data_variant": args.data_variant,
        "imagery_preprocessing": "reflectance_224_v1",
        "imagery_band_selection": "all_available_v1" if args.all_bands else "metadata_v1",
        "input_bands": list(getattr(args, "input_band_names", ())),
        "benchmark": str(args.benchmark),
        "manifest": str(args.manifest),
        "source": args.source,
        "all_bands": args.all_bands,
        "input_channels": input_channels,
        "resize": args.resize,
        "resize_size": 242 if args.resize else None,
        "crop_size": 224,
        "crop_method": "center",
        "random_horizontal_flip": True,
        "target": args.target,
        "target_column": target_column,
        "evaluation_match": evaluation_match(args.target),
        "class_count": class_count,
        "budget": args.budget,
        "train_size": train_size,
        "seed": args.seed,
        "epochs": args.epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "scheduler": args.scheduler,
        "min_learning_rate": args.min_learning_rate,
        "weight_decay": args.weight_decay,
        "label_smoothing": 0.0 if uses_label_overlap(args.target) else args.label_smoothing,
        "loss": "binary_cross_entropy" if uses_label_overlap(args.target) else "cross_entropy",
        "run_tag": args.run_tag,
        "pretrained": args.pretrained,
    }




def train(args: argparse.Namespace) -> Path:
    validate_args(args)
    set_seed(args.seed)
    device = resolve_device(args.device)
    splits = load_splits(args.benchmark, args.target)
    allow_label_overlap = uses_label_overlap(args.target)
    train_rows = select_training_budget(splits.train, args.budget, args.seed)

    manifest = read_tile_manifest(args.manifest, args.source, args.data_variant)
    train_rows = attach_tiles(train_rows, manifest, args.source, args.tiles_root)
    val_rows = attach_tiles(splits.val, manifest, args.source, args.tiles_root)
    test_rows = attach_tiles(splits.test, manifest, args.source, args.tiles_root)

    args.input_band_names = dataset_band_names(
        pd.concat((train_rows, val_rows, test_rows), ignore_index=True),
        args.source, args.all_bands,
    )
    output = output_directory(args)
    output.mkdir(parents=True, exist_ok=True)
    config = experiment_config(
        args,
        splits.target_column,
        len(splits.class_names),
        len(train_rows),
        len(args.input_band_names),
    )
    resume_path = output / "resume.pt"
    identity = fingerprint({**config, "tiles_root": str(args.tiles_root)},
                           train_rows, val_rows, test_rows,
                           files=[args.manifest] if args.manifest.is_file() else [])
    progress = load_image_progress(resume_path, identity)
    (output / "selection.json").unlink(missing_ok=True)
    save_json(config, output / "config.json")
    save_classes(splits.class_names, output / "classes.csv")
    save_training_ids(train_rows, output / "train_ids.csv")

    args.class_count = len(splits.class_names)
    train_loader = make_loader(train_rows, args, training=True, device=device)
    val_loader = make_loader(val_rows, args, training=False, device=device)
    model = build_model(len(splits.class_names), len(args.input_band_names), args.pretrained).to(
        device
    )
    loss_function = (nn.BCEWithLogitsLoss() if allow_label_overlap else
                     nn.CrossEntropyLoss(label_smoothing=args.label_smoothing))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = None
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs,
            eta_min=args.min_learning_rate,
        )

    best_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    checkpoint_path = output / "checkpoint.pt"
    epoch_history = []
    best_state = None
    start_epoch = 1
    if progress is not None:
        model.load_state_dict(progress["model"])
        optimizer.load_state_dict(progress["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(progress["scheduler"])
        best_state = progress["best_model"]
        best_f1, best_epoch = progress["best_f1"], progress["best_epoch"]
        epochs_without_improvement = progress["epochs_without_improvement"]
        epoch_history = progress["history"]
        start_epoch = progress["epoch"] + 1
        restore_random_state(progress["rng"])
        print(f"Resuming after epoch {progress['epoch']}", flush=True)
    del progress

    for epoch in range(start_epoch, args.epochs + 1):
        if epochs_without_improvement >= args.patience:
            break
        # Epoch-local randomness also makes data-loader worker restarts reproducible.
        set_seed(args.seed + epoch)
        for loader in (train_loader, val_loader):
            if loader.generator is not None:
                loader.generator.manual_seed(args.seed + epoch)
        learning_rate = optimizer.param_groups[0]["lr"]
        train_loss, train_true, train_pred, _ = run_epoch(
            model, train_loader, loss_function, device, optimizer
        )
        val_loss, val_true, val_pred, _ = run_epoch(
            model, val_loader, loss_function, device
        )
        val_metrics = validation_metrics(val_rows, val_pred, splits.class_names)
        log_values = {
            "epoch": epoch,
            "learning_rate": learning_rate,
            "train/loss": train_loss,
            "val/loss": val_loss,
            "val/f1_macro": val_metrics["f1_macro"],
        }
        epoch_history.append(log_values)
        print(
            f"Epoch {epoch:02d}: lr={learning_rate:.2e}, "
            f"train loss={train_loss:.4f}, "
            f"val loss={val_loss:.4f}, val macro-F1={val_metrics['f1_macro']:.4f}",
            flush=True,
        )

        if scheduler is not None:
            scheduler.step()

        if val_metrics["f1_macro"] > best_f1:
            best_f1 = val_metrics["f1_macro"]
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        else:
            epochs_without_improvement += 1

        save_image_progress(resume_path, {
            "identity": identity, "epoch": epoch, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "best_model": best_state, "best_f1": best_f1, "best_epoch": best_epoch,
            "epochs_without_improvement": epochs_without_improvement,
            "history": epoch_history, "rng": random_state(),
        })
        with atomic_path(output / "epoch_history.csv") as temporary:
            pd.DataFrame(epoch_history).to_csv(temporary, index=False)
        if epochs_without_improvement >= args.patience:
            print(f"Early stopping after epoch {epoch}", flush=True)
            break

    model.load_state_dict(best_state)
    if not args.csv_only:
        with atomic_path(checkpoint_path) as temporary:
            torch.save({"model_state_dict": best_state, "config": config,
                        "class_names": splits.class_names, "best_epoch": best_epoch,
                        "best_val_f1_macro": best_f1}, temporary)

    evaluation_rows = {"train": train_rows, "val": val_rows, "test": test_rows}
    for split_name, rows in evaluation_rows.items():
        loader = make_loader(rows, args, training=False, device=device)
        _, _, _, _, probabilities = run_epoch(
            model, loader, loss_function, device, collect_probabilities=True,
        )
        save_predictions(
            rows, probabilities, splits.class_names,
            output / f"{split_name}_predictions.csv",
            training_labels=training_label_indices(train_rows),
        )
    finish_prediction_run(output, {
        "best_epoch": best_epoch,
        "best_val_f1_macro": best_f1,
        "selection_metric_scope": "all_validation_rows_full_benchmark_vocabulary",
    }, csv_only=args.csv_only)


    resume_path.unlink(missing_ok=True)
    print(f"Wrote results to {output}")
    return output


def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    train(parse_args())


if __name__ == "__main__":
    main()
