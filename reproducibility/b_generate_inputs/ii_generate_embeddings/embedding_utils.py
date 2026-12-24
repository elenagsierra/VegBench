"""Utilities shared by embedding-generation scripts."""

from __future__ import annotations

import os
from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    import torch

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from benchmark_inputs import DEFAULT_SURVEYS, load_surveys

DEFAULT_METADATA_COLUMNS = [
    "survey_point_id",
    "longitude",
    "latitude",
    "alliance_label",
]

def resolve_model_weight_dir(repo_root: Path) -> Path:
    """Resolve MODEL_WEIGHT_DIR under ``<repo_root>/reproducibility`` by default.
    Existing environment variables take precedence over values loaded from
    ``<repo_root>/.env``.
    """

    repo_root = Path(repo_root).resolve()
    load_dotenv(repo_root / ".env", override=False)

    configured = os.environ.get("MODEL_WEIGHT_DIR")
    if configured:
        path = Path(configured).expanduser()
        if not path.is_absolute():
            raise ValueError(
                "MODEL_WEIGHT_DIR must be an absolute path when specified; "
                f"got {configured!r}"
            )
        return path.resolve()

    return repo_root / "reproducibility" / "model_weights"


def resolve_device(name: str) -> torch.device:
    import torch

    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(name)


def load_manifest(
    path: Path,
    source: str,
    tiles_root: Path,
    *,
    metadata_columns: Sequence[str] = (),
    data_variant: str | None = None,
    require_tiles: bool = True,
) -> pd.DataFrame:
    """Join successful current-downloader records to the selected benchmark.

    Filter mode before deduplicating reruns. Keep one row per survey even when
    multiple surveys share the same cached tile.
    """
    if data_variant is None:
        raise ValueError('Specify data_variant to avoid mixing fixed and coregistered tiles')
    manifest = pd.read_csv(path, dtype=str, keep_default_na=False)
    manifest = manifest.loc[manifest['mode'].eq(data_variant) & manifest.source.eq(source)]
    manifest = manifest.loc[manifest.status.eq('ok')].drop_duplicates('SurveyID', keep='last')
    surveys = load_surveys(data_variant)
    frame = surveys.merge(manifest[['SurveyID', 'path', 'bands', 'acquisition_dates']],
                          on='SurveyID', how='inner', validate='one_to_one')
    if frame.empty:
        raise ValueError(f'No successful {source} tiles for {data_variant}')
    print(f'{source}: {len(frame):,}/{len(surveys):,} benchmark surveys have successful tiles')
    frame['tile'] = frame['path']
    if source == 'sentinel':
        def canonical_bands(value):
            return json.dumps([f'B{int(b[1:]):02d}' if b[1:].isdigit() else b for b in json.loads(value)])
        frame['sentinel_bands'] = frame.bands.map(canonical_bands)
    if require_tiles:
        paths = frame.tile.map(tiles_root.__truediv__)
        missing = paths.map(lambda tile: not tile.is_file())
        if missing.any():
            raise FileNotFoundError(paths[missing].iloc[0])
    return frame[['survey_point_id', 'alliance_label', 'tile', *metadata_columns]].reset_index(drop=True)


def save_embeddings(
    manifest: pd.DataFrame,
    embeddings: Any,
    embedding_size: int,
    output: Path,
    *,
    digits: int = 4,
) -> None:
    """Save metadata and embeddings paired in their current row order.
    """
    if hasattr(embeddings, "detach"):
        embeddings = embeddings.detach().cpu().numpy()
    embeddings = np.asarray(embeddings)
    if embeddings.shape != (len(manifest), embedding_size):
        raise ValueError(
            f"Expected {(len(manifest), embedding_size)}, got {embeddings.shape}"
        )

    columns = [
        f"embedding_{index:0{digits}d}" for index in range(embedding_size)
    ]
    frame = pd.concat(
        [manifest.reset_index(drop=True), pd.DataFrame(embeddings, columns=columns)],
        axis=1,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.parquet")
    frame.to_parquet(temporary, engine="pyarrow", index=False)
    temporary.replace(output)


# Used by DINO models


def load_dino_model(
    checkpoint: Path, device: Any, img_size: int
) -> Any:
    import torch
    import timm
    from timm.models.eva import checkpoint_filter_fn

    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    model = timm.create_model(
        "vit_large_patch16_dinov3_qkvb",
        pretrained=False,
        num_classes=0,
        global_pool="token",
        img_size=img_size,
    )
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(checkpoint_filter_fn(state, model), strict=True)
    return model.eval().to(device, dtype=torch.float32)
