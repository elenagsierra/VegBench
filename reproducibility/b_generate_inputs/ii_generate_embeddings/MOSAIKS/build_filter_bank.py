"""Build a MOSAIKS filter bank from statewide NAIP 2018 that excludes buffered regions."""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

# An active Conda environment can export paths to an incompatible PROJ/GDAL
# installation. Rasterio, Fiona, and PyProj wheels carry compatible data files.
for variable in ("GDAL_DATA", "GDAL_DRIVER_PATH", "PROJ_DATA", "PROJ_LIB"):
    os.environ.pop(variable, None)

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
import torch
from dotenv import load_dotenv
from pyproj import Transformer
from rasterio.windows import Window
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[4]
EMBEDDING_ROOT = Path(__file__).resolve().parents[1]
MODULE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(EMBEDDING_ROOT))
sys.path.insert(0, str(MODULE_ROOT))

import embedding_utils as eu
from generate_embeddings import (
    MOSAIKS_CANDIDATE_PATCHES,
    MOSAIKS_FILTER_SEED,
    MOSAIKS_NUM_FILTERS,
    MOSAIKS_PATCH_SIZE,
    NAIP_FILTER_CHIP_SIZE,
    NAIP_NATIVE_GSD_M,
    default_naip_filter_bank,
    normalize_patches,
)

from data_variants import add_data_variant_argument, embeddings_root

METRIC_CRS = "EPSG:3310"
# The canonical statewide benchmark protocol separates survey neighborhoods by
# 4,752 m. Applying it to every survey makes this empirical bank independent of
# any particular train/validation/test assignment.
SURVEY_EXCLUSION_RADIUS_M = 4_752


def resolve_data_path(cli_path: Path | None, environment_name: str) -> Path | None:
    """Resolve an explicit path before an environment-configured absolute path."""
    if cli_path is not None:
        return cli_path.expanduser()
    configured = os.environ.get(environment_name)
    if not configured:
        return None
    path = Path(configured).expanduser()
    if not path.is_absolute():
        raise ValueError(
            f"{environment_name} must be an absolute path when specified; "
            f"got {configured!r}"
        )
    return path.resolve()


def resolve_naip_inputs(root=None, index=None):
    """Use explicit paths first, then the shared footprint/archive layout."""
    root = resolve_data_path(root, 'NAIP_2018_ROOT')
    index = resolve_data_path(index, 'NAIP_2018_INDEX')
    footprints = resolve_data_path(None, 'NAIP_TIFF_SHPFILES')
    if footprints is not None:
        if index is None:
            candidates = sorted((footprints / 'ca_shpfl_2018').glob('*.shp'))
            if len(candidates) != 1:
                raise ValueError('Expected one California 2018 shapefile under '
                                 f'{footprints / "ca_shpfl_2018"}; set --naip-index explicitly')
            index = candidates[0]
        if root is None:
            candidate = footprints.parent / '2018/ca_060cm_2018'
            if candidate.is_dir():
                root = candidate
    if root is None or index is None:
        raise ValueError('Set NAIP_TIFF_SHPFILES, or provide --naip-root/--naip-index '
                         '(NAIP_2018_ROOT and NAIP_2018_INDEX override the shared layout)')
    if not root.is_dir() or not index.is_file():
        raise ValueError(f'NAIP archive or footprint index is missing: {root}, {index}')
    return root, index


def parse_args() -> argparse.Namespace:
    load_dotenv(REPO_ROOT / ".env", override=False)
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_variant_argument(parser)
    parser.add_argument(
        "--naip-root",
        type=Path,
        help="NAIP 2018 TIFF root; defaults to NAIP_2018_ROOT or the shared archive layout.",
    )
    parser.add_argument(
        "--naip-index",
        type=Path,
        help="Footprint index; defaults to NAIP_2018_INDEX or NAIP_TIFF_SHPFILES/ca_shpfl_2018/*.shp.",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        args.naip_root, args.naip_index = resolve_naip_inputs(args.naip_root, args.naip_index)
    except ValueError as error:
        parser.error(str(error))
    if args.output is None:
        output_root = embeddings_root(REPO_ROOT, args.data_variant) / "MOSAIKS"
        args.output = default_naip_filter_bank(output_root)
    return args


def load_exclusion_geometry(data_variant: str) -> tuple[object, int]:
    """Buffer every canonical survey location for one data variant."""
    surveys = eu.load_surveys(data_variant)
    points = gpd.GeoSeries(
        gpd.points_from_xy(surveys["longitude"], surveys["latitude"]),
        crs="EPSG:4326",
    ).to_crs(METRIC_CRS)
    exclusion = shapely.union_all(points.buffer(SURVEY_EXCLUSION_RADIUS_M).array)
    return exclusion, len(surveys)


def resolve_naip_path(root: Path, row: object) -> Path:
    """Resolve a raw NAIP TIFF from its footprint-index fields."""
    return root / str(row.APFONAME)[:5] / str(row.FileName)


def sample_chip_centers(
    tiles: gpd.GeoDataFrame,
    exclusion_geometry: object,
    rng: np.random.Generator,
) -> gpd.GeoDataFrame:
    """Sample one random chip center within each strictly eligible tile."""
    half_diagonal_m = (
        NAIP_FILTER_CHIP_SIZE * NAIP_NATIVE_GSD_M * math.sqrt(2) / 2
    )
    sample_areas = tiles.geometry.buffer(-half_diagonal_m).difference(
        shapely.buffer(exclusion_geometry, half_diagonal_m)
    )
    eligible = tiles.loc[~sample_areas.is_empty].copy()
    eligible["sample_area"] = sample_areas.loc[eligible.index]
    sampled = gpd.GeoSeries(
        eligible["sample_area"], index=eligible.index, crs=tiles.crs
    ).sample_points(size=1, rng=rng)
    eligible["chip_center"] = shapely.get_geometry(sampled.array, 0)
    return eligible.reset_index(drop=True)


def read_chip(tile_path: Path, chip_center: object) -> tuple[np.ndarray, int, int]:
    """Read one native-resolution RGB chip around its randomly sampled center."""
    with rasterio.open(tile_path) as tile:
        to_raster = Transformer.from_crs(METRIC_CRS, tile.crs, always_xy=True)
        x, y = to_raster.transform(chip_center.x, chip_center.y)
        row, column = tile.index(x, y)
        half = NAIP_FILTER_CHIP_SIZE // 2
        window = Window(
            column - half,
            row - half,
            NAIP_FILTER_CHIP_SIZE,
            NAIP_FILTER_CHIP_SIZE,
        )
        image = tile.read((1, 2, 3), window=window, out_dtype="float32")
    return image / 255, int(row), int(column)


def sample_patches(
    image: np.ndarray,
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw original-MOSAIKS 3x3 patches uniformly within one image."""
    channels, height, width = image.shape
    ys = rng.integers(0, height - MOSAIKS_PATCH_SIZE + 1, size=count)
    xs = rng.integers(0, width - MOSAIKS_PATCH_SIZE + 1, size=count)
    patches = np.empty(
        (count, channels, MOSAIKS_PATCH_SIZE, MOSAIKS_PATCH_SIZE),
        dtype="float32",
    )
    for index, (y, x) in enumerate(zip(ys, xs, strict=True)):
        patches[index] = image[
            :, y : y + MOSAIKS_PATCH_SIZE, x : x + MOSAIKS_PATCH_SIZE
        ]
    return patches


def build(args: argparse.Namespace) -> Path:
    if args.output.is_file() and not args.overwrite:
        print(f"Filter bank already exists: {args.output}")
        return args.output

    tiles = gpd.read_file(args.naip_index)
    tiles["tile_path"] = [
        resolve_naip_path(args.naip_root, row) for row in tiles.itertuples()
    ]
    available = tiles["tile_path"].map(Path.is_file)
    missing_tiles = int((~available).sum())
    if missing_tiles:
        print(f"Skipping {missing_tiles:,} indexed NAIP TIFFs absent from the archive")
    tiles = (
        tiles.loc[available]
        .sort_values(["FileName", "APFONAME"])
        .to_crs(METRIC_CRS)
        .reset_index(drop=True)
    )

    exclusion, survey_count = load_exclusion_geometry(args.data_variant)
    rng = np.random.default_rng(MOSAIKS_FILTER_SEED)
    eligible = sample_chip_centers(tiles, exclusion, rng)
    excluded_tiles = len(tiles) - len(eligible)
    if eligible.empty:
        raise ValueError('No available NAIP tiles remain outside the survey exclusion buffers')

    base_patches, extra_patch_count = divmod(
        MOSAIKS_CANDIDATE_PATCHES, len(eligible)
    )
    extra_patch_tiles = set(
        rng.choice(len(eligible), extra_patch_count, replace=False).tolist()
        if extra_patch_count
        else []
    )
    patch_groups: list[np.ndarray] = []
    sample_rows: list[dict] = []
    for tile_index, row in enumerate(
        tqdm(
            eligible.itertuples(index=False),
            total=len(eligible),
            desc="Statewide NAIP filter chips",
        )
    ):
        image, raster_row, raster_column = read_chip(row.tile_path, row.chip_center)
        patches_for_chip = base_patches + int(tile_index in extra_patch_tiles)
        patch_groups.append(sample_patches(image, patches_for_chip, rng))
        sample_rows.append(
            {
                "filename": str(row.FileName),
                "apfo": str(row.APFONAME)[:5],
                "x_3310": row.chip_center.x,
                "y_3310": row.chip_center.y,
                "row": raster_row,
                "column": raster_column,
                "patches_sampled": patches_for_chip,
            }
        )

    patches = normalize_patches(np.concatenate(patch_groups))
    selected = rng.choice(len(patches), MOSAIKS_NUM_FILTERS, replace=False)
    filters = torch.from_numpy(patches[selected])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_filter = args.output.with_suffix(".tmp.pt")
    torch.save({"filters": filters}, temporary_filter)
    temporary_filter.replace(args.output)

    samples_path = args.output.with_name("samples.parquet")
    temporary_samples = samples_path.with_suffix(".tmp.parquet")
    samples = pd.DataFrame(sample_rows)
    samples.to_parquet(
        temporary_samples, engine="pyarrow", compression="zstd", index=False
    )
    temporary_samples.replace(samples_path)

    print(
        f"Wrote {len(filters):,} filters from {len(eligible):,} NAIP tiles to "
        f"{args.output} ({survey_count:,} surveys buffered "
        f"{SURVEY_EXCLUSION_RADIUS_M:,} m; {excluded_tiles:,} tiles excluded spatially)"
    )
    return args.output


def main() -> None:
    build(parse_args())


if __name__ == "__main__":
    main()
