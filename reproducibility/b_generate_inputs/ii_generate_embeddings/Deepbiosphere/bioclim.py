"""Prepare and cache the Bioclim inputs used by Deepbiosphere."""

from __future__ import annotations

import json
from pathlib import Path

import fiona
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask as raster_mask
from rasterio.warp import transform_geom
from tqdm import tqdm


# Bioclim order Deepbiosphere expects
BIOCLIM_FEATURE_ORDER = (
    "bio_05",
    "bio_02",
    "bio_11",
    "bio_16",
    "bio_18",
    "bio_03",
    "bio_04",
    "bio_19",
    "bio_17",
    "bio_10",
    "bio_13",
    "bio_14",
    "bio_09",
    "bio_07",
    "bio_15",
    "bio_12",
    "bio_01",
    "bio_06",
    "bio_08",
)


def resolve_rasters(raster_dir: Path) -> list[Path]:
    rasters = [
        raster_dir / f"wc2.1_30s_bio_{int(feature[-2:])}.tif"
        for feature in BIOCLIM_FEATURE_ORDER
    ]
    missing = [path for path in rasters if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing[0])
    return rasters


def load_state_outline(path: Path, raster_crs: rasterio.crs.CRS) -> list[dict]:
    with fiona.open(path) as states:
        return [
            transform_geom(states.crs, raster_crs, feature["geometry"])
            for feature in states
        ]


def get_bioclim_rasters(
    raster_dir: Path,
    state_boundary: Path,
) -> list[tuple[np.ma.MaskedArray, rasterio.Affine]]:
    """Load and normalize rasters as in Deepbiosphere's Build_Data.py."""

    rasters = []
    for path in tqdm(resolve_rasters(raster_dir), desc="Prepare Bioclim rasters"):
        with rasterio.open(path) as source:
            state_outline = load_state_outline(state_boundary, source.crs)
            cropped, transform = raster_mask(
                source,
                state_outline,
                crop=True,
                pad=True,
                all_touched=True,
            )
        masked = np.ma.masked_array(cropped, mask=cropped == cropped.min())
        normalized = (masked - masked.mean()) / np.std(masked)
        rasters.append((normalized, transform))
    return rasters


def impute_climate(
    raster: np.ma.MaskedArray,
    value: np.ndarray,
    distance: int,
    row: int,
    col: int,
) -> np.ndarray:
    """Find the next valid pixel using Deepbiosphere's original search."""

    height, width = raster.shape[1:]
    if distance > width or distance > height:
        return value
    for local_row in range(max(row - distance, 0), min(row + distance + 1, height)):
        for local_col in range(max(col - distance, 0), min(col + distance + 1, width)):
            value = raster[:, local_row, local_col]
            if not np.isnan(value[0]) and not np.ma.is_masked(value[0]):
                return value
    return impute_climate(raster, value, distance + 1, row, col)


def sample_bioclim(
    manifest: pd.DataFrame,
    rasters: list[tuple[np.ma.MaskedArray, rasterio.Affine]],
) -> np.ndarray:
    values = []
    transform = rasters[0][1]
    coordinates = zip(manifest["longitude"], manifest["latitude"], strict=True)
    for longitude, latitude in tqdm(
        coordinates,
        total=len(manifest),
        desc="Sample Bioclim",
    ):
        row, col = rasterio.transform.rowcol(transform, longitude, latitude)
        climate = []
        for raster, _ in rasters:
            value = raster[0, row, col]
            if np.ma.is_masked(value) or np.isnan(value):
                value = impute_climate(raster, value, 1, row, col)
            climate.append(np.asarray(value).reshape(-1)[0])
        values.append(climate)
    return np.asarray(values, dtype=np.float32)


def write_cache(
    cache: pd.DataFrame,
    parquet_path: Path,
    json_path: Path,
) -> None:
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = parquet_path.with_suffix(".tmp.parquet")
    cache.to_parquet(temporary, engine="pyarrow", index=False)
    temporary.replace(parquet_path)
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(
            {"BIOCLIM_FEATURE_ORDER": list(BIOCLIM_FEATURE_ORDER)},
            file,
            indent=2,
        )
        file.write("\n")


def load_or_create_cache(
    manifest: pd.DataFrame,
    raster_dir: Path,
    state_boundary: Path,
    parquet_path: Path,
    json_path: Path,
    *,
    overwrite: bool = False,
) -> np.ndarray:
    if parquet_path.is_file() and not overwrite:
        with json_path.open(encoding="utf-8") as file:
            metadata = json.load(file)
        if metadata["BIOCLIM_FEATURE_ORDER"] != list(BIOCLIM_FEATURE_ORDER):
            raise ValueError("Cached Bioclim feature order does not match the model")
        cache = pd.read_parquet(parquet_path, engine="pyarrow")
    else:
        cache = pd.DataFrame(
            columns=[
                "survey_point_id",
                "longitude",
                "latitude",
                *BIOCLIM_FEATURE_ORDER,
            ]
        )

    cached_ids = set(cache["survey_point_id"].astype(str))
    pending = manifest[~manifest["survey_point_id"].astype(str).isin(cached_ids)]
    if not pending.empty:
        climate = sample_bioclim(
            pending,
            get_bioclim_rasters(raster_dir, state_boundary),
        )
        new_rows = pending[["survey_point_id", "longitude", "latitude"]].copy()
        new_rows[list(BIOCLIM_FEATURE_ORDER)] = climate
        cache = pd.concat((cache, new_rows), ignore_index=True)
        write_cache(cache, parquet_path, json_path)

    aligned = manifest[["survey_point_id"]].merge(
        cache[["survey_point_id", *BIOCLIM_FEATURE_ORDER]],
        on="survey_point_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )
    if aligned[list(BIOCLIM_FEATURE_ORDER)].isna().any().any():
        raise ValueError("Bioclim cache is missing surveys from the manifest")
    return np.array(aligned[list(BIOCLIM_FEATURE_ORDER)], dtype=np.float32, copy=True)
