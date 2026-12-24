"""Tile datasets shared by imagery-based embedding generators."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import rasterio
import torch
from torch.utils.data import Dataset

from spatial_utils import center_crop

TAXABIND_RGB_BANDS = ("B04", "B03", "B02")
TAXABIND_IMAGE_SIZE = 224
TAXABIND_MEAN = (0.485, 0.456, 0.406)
TAXABIND_STD = (0.229, 0.224, 0.225)

class CrispTileDataset(Dataset):
    """Load and normalize RGB-NIR NAIP tiles for CRISP.

    Historical RGB-only NAIP tiles receive a constant NIR channel equal to
    CRISP's NIR training mean. Its value is therefore zero after normalization.
    """

    def __init__(
        self,
        tiles: list[Path],
        mean: Sequence[float],
        std: Sequence[float],
        image_size: int,
    ) -> None:

        self.tiles = tiles
        self.mean = torch.tensor(mean, dtype=torch.float32).view(4, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(4, 1, 1)
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, index: int) -> torch.Tensor:
        path = self.tiles[index]
        with rasterio.open(path) as tile:
            image = (
                torch.from_numpy(tile.read(tuple(range(1, tile.count + 1))))
                .to(dtype=torch.float32)
                .div_(255)
            )

        if image.shape[0] == 3:
            nir = torch.full_like(image[:1], self.mean[3, 0, 0].item())
            image = torch.cat((image, nir), dim=0)

        image = center_crop(image, self.image_size)
        return (image.clamp_(0, 1) - self.mean) / self.std


class DeepbiosphereTileDataset(CrispTileDataset):
    """Pair CRISP-equivalent four-band NAIP preprocessing with Bioclim inputs."""

    def __init__(
        self,
        tiles: list[Path],
        climate: torch.Tensor,
        mean: Sequence[float],
        std: Sequence[float],
        image_size: int,
        climate_size: int,
    ) -> None:
        super().__init__(tiles, mean, std, image_size)
        self.climate = torch.as_tensor(climate, dtype=torch.float32)
        expected = (len(tiles), climate_size)
        if tuple(self.climate.shape) != expected:
            raise ValueError(
                f"Expected Deepbiosphere climate inputs shaped {expected}, "
                f"got {tuple(self.climate.shape)}"
            )
        if not torch.isfinite(self.climate).all():
            raise ValueError("Deepbiosphere climate inputs contain non-finite values")

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return super().__getitem__(index), self.climate[index]


class TaxaBindSentinelDataset(Dataset[torch.Tensor]):
    """Load Sentinel RGB tiles using the TaxaBind satellite preprocessing."""

    def __init__(self, rows: Sequence[Mapping[str, Any]], tiles_root: Path) -> None:
        self.rows = list(rows)
        self.tiles_root = Path(tiles_root)
        self.mean = torch.tensor(TAXABIND_MEAN).view(3, 1, 1)
        self.std = torch.tensor(TAXABIND_STD).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> torch.Tensor:
        row = self.rows[index]
        bands = json.loads(row["sentinel_bands"])
        band_indexes = tuple(bands.index(band) + 1 for band in TAXABIND_RGB_BANDS)

        with rasterio.open(self.tiles_root / str(row["tile"])) as tile:
            image = torch.from_numpy(
                tile.read(indexes=band_indexes, out_dtype="float32")
            )

        image = center_crop(image, TAXABIND_IMAGE_SIZE)
        image = image.clamp_(0, 1)
        return (image - self.mean) / self.std


class DinoTileDataset(Dataset):
    """Load and normalize RGB tiles for DINOv3-family models."""

    def __init__(
        self,
        tiles: list[Path],
        source: str,
        mean: tuple[float, float, float],
        std: tuple[float, float, float],
        image_size: int,
    ) -> None:
        self.tiles = tiles
        self.source = source
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, index: int) -> torch.Tensor:
        with rasterio.open(self.tiles[index]) as tile:
            if self.source == "naip":
                image = torch.from_numpy(tile.read((1, 2, 3))).float().div_(255)
            elif self.source == "landsat":
                image = torch.from_numpy(tile.read((3, 2, 1))).float()
            elif self.source == "sentinel":
                image = torch.from_numpy(tile.read((4, 3, 2))).float()
            else:
                raise ValueError(f"Unsupported imagery source: {self.source}")

        image = center_crop(image, self.image_size)
        return (image.clamp_(0, 1) - self.mean) / self.std
