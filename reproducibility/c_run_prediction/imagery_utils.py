"""Shared remote-sensing tile loading and ImageNet-style preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@dataclass(frozen=True)
class ImageryConfig:
    rgb_indexes: tuple[int, ...]
    scale: float
    offset: float = 0.0


IMAGERY = {
    "naip": ImageryConfig((1, 2, 3), scale=1 / 255),
    "sentinel": ImageryConfig((4, 3, 2), scale=1.0),
    # GeoTIFF order: blue, green, red, NIR, SWIR1, SWIR2.
    "landsat": ImageryConfig(
        (3, 2, 1),
        scale=1.0,
    ),
}


RGB_BANDS = {
    "naip": ("R", "G", "B"),
    "sentinel": ("B04", "B03", "B02"),
    "landsat": ("RED", "GREEN", "BLUE"),
}


def raster_band_names(tile, source: str, recorded_bands=None) -> tuple[str, ...]:
    """Resolve band names from the raster or current downloader manifest."""
    names = tile.descriptions
    if not names or not all(names):
        names = recorded_bands
        if isinstance(names, str):
            names = json.loads(names)
    if not isinstance(names, (list, tuple)) or not names:
        raise ValueError(f'{source} tile requires band-name metadata')
    names = tuple(str(name).upper() for name in names)
    if source == 'sentinel':
        names = tuple(f'B{int(name[1:]):02d}' if name.startswith('B') and name[1:].isdigit() else name for name in names)
    if source == "naip":
        aliases = {"RED": "R", "GREEN": "G", "BLUE": "B", "N": "NIR"}
        names = tuple(aliases.get(name, name) for name in names)
    if len(names) != tile.count or len(set(names)) != len(names):
        raise ValueError(f"{source} band-name metadata must uniquely describe every raster band")
    if not all(name in names for name in RGB_BANDS[source]):
        raise ValueError(f"{source} tile lacks requested RGB bands: {RGB_BANDS[source]}")
    return names


def raster_band_indexes(tile, source: str, all_bands: bool, recorded_bands=None) -> tuple[int, ...]:
    """Put RGB first, then every other available band in stable name order."""
    if not all_bands and source != "sentinel":
        return IMAGERY[source].rgb_indexes
    names = raster_band_names(tile, source, recorded_bands)
    selected = RGB_BANDS[source]
    if all_bands:
        selected += tuple(sorted(set(names) - set(selected)))
    return tuple(names.index(name) + 1 for name in selected)


def dataset_band_names(rows: pd.DataFrame, source: str, all_bands: bool) -> tuple[str, ...]:
    """Check each recorded layout before training; never discard extra bands."""
    if not all_bands:
        return RGB_BANDS[source]
    column = f"{source}_bands"
    samples = rows.drop_duplicates(column) if column in rows else rows.head(1)
    selected = None
    for _, row in samples.iterrows():
        with rasterio.open(row["tile_path"]) as tile:
            names = raster_band_names(tile, source, row.get(column))
            indexes = raster_band_indexes(tile, source, True, row.get(column))
            current = tuple(names[index - 1] for index in indexes)
        if selected is not None and current != selected:
            raise ValueError(
                f"Mixed {source} band inventories for --all-bands: {selected} vs {current}. "
                "Use a benchmark with consistent bands or harmonize the imagery first."
            )
        selected = current
    if selected is None:
        raise ValueError("Cannot infer all-band inputs from an empty dataset")
    return selected


class TileDataset(Dataset):
    """Read and preprocess remote-sensing tiles listed in a dataframe."""

    def __init__(
        self,
        rows: pd.DataFrame,
        source: str,
        all_bands: bool,
        training: bool,
        resize_size: int | None,
        crop_size: int = 224,
        band_names: tuple[str, ...] | None = None,
        class_count: int | None = None,
    ) -> None:
        self.rows = rows.reset_index(drop=True)
        self.class_count = class_count
        self.source = source
        self.all_bands = all_bands
        self.config = IMAGERY[source]
        self.band_names = band_names or dataset_band_names(rows, source, all_bands)
        extra_channels = len(self.band_names) - 3
        self.mean = IMAGENET_MEAN + [0.5] * extra_channels
        self.std = IMAGENET_STD + [0.5] * extra_channels

        transforms = []
        if resize_size is not None:
            transforms.append(v2.Resize(resize_size, antialias=True))
        transforms.append(v2.CenterCrop(crop_size))
        if training:
            transforms.append(v2.RandomHorizontalFlip())
        self.spatial_transform = v2.Compose(transforms)
        self.normalize = v2.Normalize(mean=self.mean, std=self.std)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int | torch.Tensor]:
        row = self.rows.iloc[index]
        with rasterio.open(row["tile_path"]) as tile:
            indexes = raster_band_indexes(
                tile, self.source, self.all_bands, row.get(f"{self.source}_bands")
            )
            if self.all_bands:
                names = raster_band_names(tile, self.source, row.get(f"{self.source}_bands"))
                current = tuple(names[index - 1] for index in indexes)
                if current != self.band_names:
                    raise ValueError(
                        f"Unexpected band inventory in {row['tile_path']}: "
                        f"{current}; expected {self.band_names}"
                    )
            image = tile.read(indexes, out_dtype="float32")
            valid = (tile.read_masks(indexes) > 0) & np.isfinite(image) & (image != -9999)

        image = image * self.config.scale + self.config.offset
        image = np.clip(image, 0.0, 1.0)
        for channel, mean in enumerate(self.mean):
            image[channel, ~valid[channel]] = mean

        tensor = torch.from_numpy(image)
        if min(tensor.shape[-2:]) < 224:
            raise ValueError(f'Tile is smaller than the 224x224 crop: {row["tile_path"]}')
        tensor = self.spatial_transform(tensor)
        tensor = self.normalize(tensor)
        if "label_indices" in self.rows and self.class_count is not None:
            targets = torch.zeros(self.class_count)
            targets[list(row["label_indices"])] = 1
            return tensor, targets
        return tensor, int(row["label_index"])


def read_tile_manifest(path: Path, source: str, data_variant: str) -> pd.DataFrame:
    """Select the mode/source before resolving append-only download records."""
    manifest = pd.read_csv(path, dtype=str, keep_default_na=False)
    manifest = manifest.loc[manifest['mode'].eq(data_variant) & manifest.source.eq(source)
                            & manifest.status.eq('ok')].drop_duplicates('SurveyID', keep='last')
    return manifest[['SurveyID', 'status', 'path', 'bands']].rename(columns={
        'SurveyID': 'survey_point_id', 'status': f'{source}_status',
        'path': f'{source}_tile', 'bands': f'{source}_bands'})


def attach_tiles(
    rows: pd.DataFrame,
    manifest: pd.DataFrame,
    source: str,
    tiles_root: Path,
) -> pd.DataFrame:
    """Attach successful imagery paths and verify that every tile exists."""
    status_column = f"{source}_status"
    tile_column = f"{source}_tile"
    columns = ["survey_point_id", status_column, tile_column]
    if f"{source}_bands" in manifest:
        columns.append(f"{source}_bands")
    source_manifest = manifest[columns]
    merged = rows.merge(
        source_manifest, on="survey_point_id", how="left", validate="one_to_one"
    )
    invalid = merged[status_column].ne("ok") | merged[tile_column].isna()
    if invalid.any():
        raise ValueError(
            f"{int(invalid.sum())} labeled rows lack successful {source} imagery"
        )

    merged["tile_path"] = merged[tile_column].map(lambda path: tiles_root / path)
    missing = [path for path in merged["tile_path"] if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} tiles; first missing: {missing[0]}")
    return merged
