"""Extract the center pixel from each survey's imagery tile."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# An active Conda environment can export paths to an incompatible PROJ/GDAL
# installation. Rasterio wheels carry their own compatible data files.
for variable in ("GDAL_DATA", "GDAL_DRIVER_PATH", "PROJ_DATA", "PROJ_LIB"):
    os.environ.pop(variable, None)

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

REPO_ROOT = Path(__file__).resolve().parents[4]
EMBEDDING_ROOT = Path(__file__).resolve().parents[1]
BASELINE_ROOT = Path(__file__).resolve().parent
for module_root in (EMBEDDING_ROOT, BASELINE_ROOT):
    if str(module_root) not in sys.path:
        sys.path.insert(0, str(module_root))

import embedding_utils as eu
from baseline_utils import ExtractedFeatures, write_extracted_features

from data_variants import (
    add_data_variant_argument,
    embeddings_root,
    imagery_root,
)

SOURCE_BANDS = {
    "landsat": ("blue", "green", "red", "nir08", "swir16", "swir22"),
    "naip": ("R", "G", "B", "N"),
    "sentinel": ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"),
}
DISPLAY_NAMES = {"landsat": "Landsat center pixel", "naip": "NAIP center pixel", "sentinel": "Sentinel-2 center pixel"}


def feature_columns(source: str) -> tuple[str, ...]:
    return tuple(f"{source}_{band.lower()}" for band in SOURCE_BANDS[source])


def extract_center_pixels(
    manifest: pd.DataFrame, tiles_root: Path, source: str
) -> ExtractedFeatures:
    """Read every band from the pixel nearest each tile's center."""
    bands = SOURCE_BANDS[source]
    columns = feature_columns(source)
    values: list[np.ndarray] = []
    missing_counts = np.zeros(len(bands), dtype=np.int64)
    tile_shapes: set[tuple[int, int]] = set()
    for row in manifest.itertuples(index=False):
        tile_path = tiles_root / str(row.tile)
        with rasterio.open(tile_path) as tile:
            center_row = tile.height // 2
            center_column = tile.width // 2
            pixel = tile.read(
                window=Window(center_column, center_row, 1, 1),
                masked=True,
            )[:, 0, 0]
            mask = np.ma.getmaskarray(pixel) | (np.ma.getdata(pixel) == -9999)
            raw = pixel.astype(np.float32).filled(np.nan)
            raw[mask] = np.nan
            if len(raw) == 3 and source == 'naip':
                raw = np.append(raw, np.nan)
                mask = np.append(mask, True)
            if len(raw) != len(bands):
                raise ValueError(f'Unexpected band count in {tile_path}')
            values.append(raw)
            missing_counts += mask
            tile_shapes.add((tile.height, tile.width))

    matrix = np.stack(values) if values else np.empty((0, len(bands)), dtype=np.float32)
    frame = pd.DataFrame(matrix, columns=columns)
    frame.insert(0, "survey_point_id", manifest["survey_point_id"].astype(str).tolist())
    provenance = {
        "name": f"{source}_center_pixel",
        "display_name": DISPLAY_NAMES[source],
        "kind": "tile_center_pixel",
        "survey_count": len(frame),
        "feature_count": len(columns),
        "feature_columns": list(columns),
        "source": source,
        "source_bands": list(bands),
        "stored_values": "raw",
        "pixel_selection": "row=height//2, column=width//2",
        "tile_shapes": [list(shape) for shape in sorted(tile_shapes)],
        "missing_counts": {
            column: int(missing_counts[index]) for index, column in enumerate(columns)
        },
        "rows_with_missing": int(frame.iloc[:, 1:].isna().any(axis=1).sum()),
    }
    return ExtractedFeatures(frame, provenance)


def parse_args(default_source: str | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_variant_argument(parser)
    parser.add_argument(
        "--source",
        choices=tuple(SOURCE_BANDS),
        default=default_source,
        required=default_source is None,
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Defaults to imagery/manifest.csv.",
    )
    parser.add_argument(
        "--tiles-root",
        type=Path,
        help="Defaults to imagery/.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        help="Defaults to embeddings_<data-variant>/.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    default_tiles = imagery_root(REPO_ROOT)
    args.tiles_root = args.tiles_root or default_tiles
    args.manifest = args.manifest or default_tiles / "manifest.csv"
    args.output_root = args.output_root or embeddings_root(REPO_ROOT, args.data_variant)
    return args


def main(default_source: str | None = None) -> None:
    args = parse_args(default_source)
    output = args.output_root / "Baselines" / f"{args.source.upper()}_CENTER_PIXEL"
    if (output / "embeddings.parquet").exists() and not args.overwrite:
        print(f"Output already exists at {output}; use --overwrite to replace it")
        return
    manifest = eu.load_manifest(
        args.manifest,
        args.source,
        args.tiles_root,
        data_variant=args.data_variant,
    )
    extracted = extract_center_pixels(manifest, args.tiles_root, args.source)
    extracted.provenance["tile_manifest"] = str(args.manifest.resolve())
    write_extracted_features(extracted, output)
    print(f"Wrote {len(extracted.frame):,} {args.source} center pixels to {output}")


if __name__ == "__main__":
    main()
