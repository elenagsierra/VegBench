"""Manifest-driven extraction of expert-derived features."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform

SOURCE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE_ROOT))
SURVEY_CRS = 'EPSG:4326'
from embedding_utils import DEFAULT_METADATA_COLUMNS
SURVEY_ID_COLUMN, SURVEY_X_COLUMN, SURVEY_Y_COLUMN = DEFAULT_METADATA_COLUMNS[:3]


@dataclass(frozen=True)
class ExtractedFeatures:
    """An extracted feature table and the provenance needed to reproduce it."""

    frame: pd.DataFrame
    provenance: dict[str, Any]


def load_manifest(path: Path) -> dict[str, Any]:
    """Read and minimally validate an expert-feature source manifest."""
    with path.open(encoding="utf-8") as file:
        manifest = json.load(file)
    required = {"name", "display_name", "kind", "output"}
    missing = sorted(required.difference(manifest))
    if missing:
        raise ValueError(f"{path} is missing keys: {', '.join(missing)}")
    kind = manifest["kind"]
    if kind not in {"coordinates", "raster"}:
        raise ValueError(
            f"{path}: unsupported kind {kind!r}; expected coordinates or raster"
        )
    if kind == "raster":
        input_missing = sorted({"inputs", "sampling"}.difference(manifest))
        if input_missing:
            raise ValueError(f"{path} is missing keys: {', '.join(input_missing)}")
        if manifest["sampling"].get("method") != "nearest":
            raise ValueError(f"{path}: raster sampling method must be 'nearest'")
    return manifest


def _expand_path(value: str) -> Path:
    expanded = os.path.expandvars(os.path.expanduser(value))
    unresolved = re.findall(r"\$\{[^}]+\}|\$[A-Za-z_][A-Za-z0-9_]*", expanded)
    if unresolved:
        raise ValueError(f"Unresolved environment variable in path {value!r}")
    return Path(expanded)


def discover_rasters(
    inputs: dict[str, Any], expert_features_root: Path | None = None
) -> list[Path]:
    """Discover a deterministic raster list and optionally enforce exact filenames."""
    pattern = inputs.get("glob")
    if not isinstance(pattern, str) or not pattern:
        raise ValueError("Raster inputs must define a non-empty 'glob'")
    expanded = _expand_path(pattern)
    if not expanded.is_absolute() and expert_features_root is not None:
        expanded = expert_features_root / expanded
    root = expanded.parent
    if not root.is_dir():
        raise FileNotFoundError(f"Raster directory does not exist: {root}")
    rasters = sorted(path for path in root.glob(expanded.name) if path.is_file())
    rasters = [
        path for path in rasters if path.suffix.lower() in {".tif", ".tiff", ".vrt"}
    ]
    if not rasters:
        raise FileNotFoundError(f"No supported rasters match {expanded}")

    expected = inputs.get("expected_files")
    if expected is not None:
        if not isinstance(expected, list) or not all(
            isinstance(v, str) for v in expected
        ):
            raise ValueError("inputs.expected_files must be a list of filenames")
        actual_names = [path.name for path in rasters]
        if actual_names != sorted(expected):
            missing = sorted(set(expected).difference(actual_names))
            unexpected = sorted(set(actual_names).difference(expected))
            raise ValueError(
                "Raster files do not match inputs.expected_files; "
                f"missing={missing}, unexpected={unexpected}"
            )
    return rasters


def validate_surveys(surveys: pd.DataFrame) -> pd.DataFrame:
    """Return required survey columns after validating IDs and coordinates."""
    required = [SURVEY_ID_COLUMN, SURVEY_X_COLUMN, SURVEY_Y_COLUMN]
    missing = [column for column in required if column not in surveys]
    if missing:
        raise ValueError(f"Survey table is missing columns: {', '.join(missing)}")
    frame = surveys[required].copy().reset_index(drop=True)
    if frame[SURVEY_ID_COLUMN].isna().any():
        raise ValueError(f"{SURVEY_ID_COLUMN} contains missing values")
    if frame[SURVEY_ID_COLUMN].duplicated().any():
        raise ValueError(f"{SURVEY_ID_COLUMN} must be unique")
    frame[SURVEY_ID_COLUMN] = frame[SURVEY_ID_COLUMN].astype(str)
    for column in (SURVEY_X_COLUMN, SURVEY_Y_COLUMN):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if frame[column].isna().any() or not np.isfinite(frame[column]).all():
            raise ValueError(f"{column} must contain finite numeric coordinates")
    return frame


def _clean_layer_name(path: Path, output: dict[str, Any]) -> str:
    configured_name = output.get("column_name")
    if configured_name is not None:
        if not isinstance(configured_name, str) or not configured_name:
            raise ValueError("output.column_name must be a non-empty string")
        return configured_name
    name = path.stem
    prefix = str(output.get("strip_prefix", ""))
    suffix = str(output.get("strip_suffix", ""))
    if prefix and name.startswith(prefix):
        name = name[len(prefix) :]
    if suffix and name.endswith(suffix):
        name = name[: -len(suffix)]
    name = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower()
    if not name:
        raise ValueError(f"Could not derive a feature name from {path.name}")
    return f"{output.get('column_prefix', '')}{name}"


def _band_indexes(dataset: rasterio.io.DatasetReader, configured: Any) -> list[int]:
    if configured == "all":
        return list(range(1, dataset.count + 1))
    if not isinstance(configured, list) or not configured:
        raise ValueError("sampling.bands must be 'all' or a non-empty list")
    indexes = [int(value) for value in configured]
    invalid = [value for value in indexes if value < 1 or value > dataset.count]
    if invalid:
        raise ValueError(f"Invalid band indexes {invalid} for {dataset.name}")
    if len(set(indexes)) != len(indexes):
        raise ValueError(f"Duplicate band indexes for {dataset.name}")
    return indexes


def sample_raster(
    path: Path,
    points: pd.DataFrame,
    *,
    configured_bands: Any,
    output: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Sample selected bands at points after transforming points to native CRS."""
    with rasterio.open(path) as dataset:
        if dataset.crs is None:
            raise ValueError(f"Raster is missing a CRS: {path}")
        indexes = _band_indexes(dataset, configured_bands)
        xs = points[SURVEY_X_COLUMN].to_numpy(dtype=float).tolist()
        ys = points[SURVEY_Y_COLUMN].to_numpy(dtype=float).tolist()
        if str(dataset.crs) != SURVEY_CRS:
            xs, ys = transform(SURVEY_CRS, dataset.crs, xs, ys)
        outside = np.asarray(
            [
                x < dataset.bounds.left
                or x >= dataset.bounds.right
                or y <= dataset.bounds.bottom
                or y > dataset.bounds.top
                for x, y in zip(xs, ys)
            ]
        )
        if outside.any():
            raise ValueError(
                f"{path} does not cover {int(outside.sum())} survey points"
            )

        # Read each occupied block once, then restore the original point order.
        pixel_rows, pixel_cols = rasterio.transform.rowcol(dataset.transform, xs, ys)
        pixel_rows, pixel_cols = np.asarray(pixel_rows), np.asarray(pixel_cols)
        block_height, block_width = dataset.block_shapes[indexes[0] - 1]
        groups = defaultdict(list)
        for position, (row, col) in enumerate(zip(pixel_rows, pixel_cols)):
            groups[(int(row // block_height), int(col // block_width))].append(position)
        sampled = np.ma.empty((len(points), len(indexes)), dtype=dataset.dtypes[indexes[0] - 1])
        for positions in groups.values():
            rows, cols = pixel_rows[positions], pixel_cols[positions]
            # Restrict VRT reads to the occupied part of each block.
            window = rasterio.windows.Window(int(cols.min()), int(rows.min()),
                                             int(cols.max() - cols.min() + 1),
                                             int(rows.max() - rows.min() + 1))
            block = dataset.read(indexes, window=window, masked=True)
            local_rows = rows - int(window.row_off)
            local_cols = cols - int(window.col_off)
            sampled[positions] = block[:, local_rows, local_cols].T
        if sampled.shape != (len(points), len(indexes)):
            raise ValueError(f"Unexpected sampled shape {sampled.shape} for {path}")
        mask = np.ma.getmaskarray(sampled)
        values = (
            sampled.astype(np.float32).filled(np.nan)
            if mask.any()
            else np.asarray(sampled)
        )
        valid_range = output.get("valid_range")
        if valid_range is not None:
            if not (
                isinstance(valid_range, list)
                and len(valid_range) == 2
                and all(isinstance(value, (int, float)) for value in valid_range)
                and valid_range[0] <= valid_range[1]
            ):
                raise ValueError("output.valid_range must be [minimum, maximum]")
            mask |= (values < valid_range[0]) | (values > valid_range[1])
            if mask.any():
                values = np.asarray(values, dtype=np.float32)
                values[mask] = np.nan
        valid_values = values[~mask]
        if (
            not np.issubdtype(values.dtype, np.number)
            or not np.isfinite(valid_values).all()
        ):
            raise ValueError(f"{path} produced non-finite numeric feature values")

        base_name = _clean_layer_name(path, output)
        columns: dict[str, np.ndarray] = {}
        for offset, band in enumerate(indexes):
            name = base_name if len(indexes) == 1 else f"{base_name}_band_{band:02d}"
            columns[name] = values[:, offset]
        metadata = {
            "path": str(path.resolve()),
            "source_crs": str(dataset.crs),
            "point_crs": SURVEY_CRS,
            "bands": indexes,
            "columns": list(columns),
            "missing_counts": {
                name: int(mask[:, offset].sum()) for offset, name in enumerate(columns)
            },
            "rows_with_missing": int(mask.any(axis=1).sum()),
            "valid_range": valid_range,
            "dtypes": [dataset.dtypes[index - 1] for index in indexes],
            "nodata": dataset.nodata,
            "width": int(dataset.width),
            "height": int(dataset.height),
            "resolution": [float(value) for value in dataset.res],
        }
    return columns, metadata


def extract_raster_features(
    manifest: dict[str, Any],
    surveys: pd.DataFrame,
    expert_features_root: Path | None = None,
    *,
    num_workers: int = 1,
) -> ExtractedFeatures:
    """Extract every raster layer declared by a source manifest."""
    if num_workers < 1:
        raise ValueError("num_workers must be positive")
    points = validate_surveys(surveys)
    rasters = discover_rasters(manifest["inputs"], expert_features_root)
    output = manifest["output"]
    configured_bands = manifest["sampling"].get("bands", "all")

    result = pd.DataFrame({SURVEY_ID_COLUMN: points[SURVEY_ID_COLUMN]})
    raster_metadata: list[dict[str, Any]] = []
    # Every task opens its own dataset; GDAL handles are never shared by threads.
    samples = {}
    with ThreadPoolExecutor(max_workers=min(num_workers, len(rasters))) as executor:
        futures = {
            executor.submit(sample_raster, raster, points,
                            configured_bands=configured_bands, output=output): raster
            for raster in rasters
        }
        for completed, future in enumerate(as_completed(futures), 1):
            raster = futures[future]
            samples[raster] = future.result()
            print(f"{completed}/{len(rasters)}: {raster.name}", flush=True)
    for raster in rasters:
        columns, metadata = samples[raster]
        duplicates = sorted(set(result.columns).intersection(columns))
        if duplicates:
            raise ValueError(f"Duplicate extracted feature columns: {duplicates}")
        for name, values in columns.items():
            result[name] = values
        raster_metadata.append(metadata)

    provenance = {
        "name": manifest["name"],
        "display_name": manifest["display_name"],
        "kind": "raster",
        "survey_count": len(result),
        "feature_count": len(result.columns) - 1,
        "feature_columns": list(result.columns[1:]),
        "missing_counts": {
            column: int(result[column].isna().sum()) for column in result.columns[1:]
        },
        "rows_with_missing": int(result.iloc[:, 1:].isna().any(axis=1).sum()),
        "coordinates": {
            "id": SURVEY_ID_COLUMN,
            "x": SURVEY_X_COLUMN,
            "y": SURVEY_Y_COLUMN,
            "crs": SURVEY_CRS,
        },
        "sampling": manifest["sampling"],
        "rasters": raster_metadata,
    }
    return ExtractedFeatures(result, provenance)


def extract_coordinate_features(
    manifest: dict[str, Any], surveys: pd.DataFrame
) -> ExtractedFeatures:
    """Preserve authoritative WGS84 longitude and latitude as model features."""
    points = validate_surveys(surveys)
    result = points[[SURVEY_ID_COLUMN, SURVEY_X_COLUMN, SURVEY_Y_COLUMN]].copy()
    provenance = {
        "name": manifest["name"],
        "display_name": manifest["display_name"],
        "kind": "coordinates",
        "survey_count": len(result),
        "feature_count": len(result.columns) - 1,
        "feature_columns": [SURVEY_X_COLUMN, SURVEY_Y_COLUMN],
        "coordinates": {
            "id": SURVEY_ID_COLUMN,
            "x": SURVEY_X_COLUMN,
            "y": SURVEY_Y_COLUMN,
            "crs": SURVEY_CRS,
        },
    }
    return ExtractedFeatures(result, provenance)


def extract_features(
    manifest: dict[str, Any],
    surveys: pd.DataFrame,
    expert_features_root: Path | None = None,
    *,
    num_workers: int = 1,
) -> ExtractedFeatures:
    """Extract one supported manifest kind into the common feature-table shape."""
    if num_workers < 1:
        raise ValueError("num_workers must be positive")
    if manifest["kind"] == "coordinates":
        return extract_coordinate_features(manifest, surveys)
    return extract_raster_features(manifest, surveys, expert_features_root, num_workers=num_workers)


def write_extracted_features(extracted: ExtractedFeatures, output_dir: Path) -> None:
    """Atomically write the feature table and its human-readable provenance."""
    output_dir.mkdir(parents=True, exist_ok=True)
    parquet = output_dir / "embeddings.parquet"
    temporary_parquet = output_dir / "embeddings.tmp.parquet"
    extracted.frame.to_parquet(temporary_parquet, engine="pyarrow", index=False)
    temporary_parquet.replace(parquet)

    provenance = output_dir / "extraction.json"
    temporary_provenance = output_dir / "extraction.tmp.json"
    with temporary_provenance.open("w", encoding="utf-8") as file:
        json.dump(extracted.provenance, file, indent=2, sort_keys=True)
        file.write("\n")
    temporary_provenance.replace(provenance)
