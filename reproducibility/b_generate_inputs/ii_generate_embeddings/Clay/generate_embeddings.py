"""Generate hosted Clay embeddings for VegBench survey locations."""

from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[4]
EMBEDDING_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EMBEDDING_ROOT))

import embedding_utils as eu
import source_cooperative as sc

from data_variants import (
    add_data_variant_argument,
    embeddings_root,
)

MODEL_NAME = "Clay"
MODEL_VERSION = "v1.5"
SOURCES = ("naip", "sentinel")
NAIP_DIMENSIONS = 1024
DEFAULT_NAIP_YEARS = (2012, 2014, 2016, 2018, 2020)
load_dotenv(REPO_ROOT / ".env", override=False)
CONFIGURED_FOOTPRINTS_ROOT = os.environ.get("NAIP_TIFF_SHPFILES")
CONFIGURED_CACHE_ROOT = os.environ.get("CLAY_CACHE_ROOT")

CLAY_METADATA_COLUMNS = eu.DEFAULT_METADATA_COLUMNS + [
    "requested_datetime",
    "clay_status",
    "clay_model_version",
    "clay_product",
    "clay_source",
    "clay_embedding_year",
    "clay_embedding_month",
    "clay_temporal_fallback",
    "clay_partition_geohash",
    "clay_source_tile",
    "clay_chip_id",
    "clay_cell_id",
    "clay_stac_item_id",
    "clay_source_datetime",
    "clay_source_url",
    "clay_chip_geometry_wkb",
    "clay_error",
]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_variant_argument(parser)
    parser.add_argument(
        "--output-root",
        type=Path,
        help="Defaults to embeddings_<data-variant>/Clay.",
    )
    parser.add_argument("--source", choices=("all", *SOURCES), default="all")
    parser.add_argument(
        "--cache-root",
        type=Path,
        help=(
            "Defaults to CLAY_CACHE_ROOT or embeddings_<data-variant>/Clay/clay_cache."
        ),
    )
    parser.add_argument(
        "--naip-footprints-root",
        type=Path,
        help=(
            "NAIP footprint directory. Defaults to NAIP_TIFF_SHPFILES; "
            "required when generating NAIP embeddings."
        ),
    )
    parser.add_argument("--naip-state", default="ca")
    parser.add_argument(
        "--naip-years",
        type=int,
        nargs="+",
        default=list(DEFAULT_NAIP_YEARS),
    )
    parser.add_argument(
        "--sentinel-product",
        choices=tuple(sc.SENTINEL_PRODUCTS),
        default=sc.DEFAULT_SENTINEL_PRODUCT,
        help=(
            "The 1280m/256-D product has the complete monthly history. The "
            "2560m/1024-D product is closer to standard Clay inference but its "
            "hosted temporal coverage is currently sparse."
        ),
    )
    parser.add_argument("--parquet-batch-size", type=int, default=8192)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    args.output_root = args.output_root or (
        embeddings_root(REPO_ROOT, args.data_variant) / MODEL_NAME
    )
    args.cache_root = args.cache_root or (
        Path(CONFIGURED_CACHE_ROOT).expanduser()
        if CONFIGURED_CACHE_ROOT
        else args.output_root / "clay_cache"
    )
    if args.naip_footprints_root is None and CONFIGURED_FOOTPRINTS_ROOT:
        args.naip_footprints_root = Path(CONFIGURED_FOOTPRINTS_ROOT).expanduser()
    if args.source in {"all", "naip"} and args.naip_footprints_root is None:
        parser.error(
            "NAIP_TIFF_SHPFILES must be set or --naip-footprints-root provided "
            "when generating NAIP embeddings"
        )
    if args.parquet_batch_size < 1:
        parser.error("--parquet-batch-size must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not args.naip_years:
        parser.error("--naip-years must contain at least one year")
    return args


def prepare_surveys(surveys: pd.DataFrame, limit: int | None = None) -> pd.DataFrame:
    """Normalize the shared survey table for hosted Clay lookup metadata."""
    surveys = surveys.reset_index(drop=True)
    if limit is not None:
        surveys = surveys.iloc[: int(limit)].copy()
    requested = pd.to_datetime(surveys["requested_datetime"], errors="raise", utc=True)
    return pd.DataFrame(
        {
            "survey_point_id": surveys["survey_point_id"].astype(str),
            "latitude": surveys["latitude"].astype(float),
            "longitude": surveys["longitude"].astype(float),
            "requested_datetime": requested.map(lambda value: value.isoformat()),
            "alliance_label": surveys["alliance_label"],
        }
    )




def ordered_naip_years(
    requested_year: int, available_years: Sequence[int]
) -> list[int]:
    """Order NAIP vintages by temporal distance, preferring earlier ties."""
    return sorted(
        {int(year) for year in available_years},
        key=lambda year: (abs(year - int(requested_year)), year),
    )


def output_path(output_root: Path, source: str) -> Path:
    return Path(output_root) / source / "embeddings.parquet"


def _download_requests(
    keys_to_requests: dict[str, list[sc.PointRequest]],
    cache_root: Path,
) -> tuple[
    dict[Path, list[sc.PointRequest]],
    dict[Path, str],
    dict[int, list[str]],
]:
    requests_by_path: dict[Path, list[sc.PointRequest]] = {}
    urls_by_path: dict[Path, str] = {}
    errors: dict[int, list[str]] = defaultdict(list)
    for position, key in enumerate(sorted(keys_to_requests), start=1):
        url = sc.source_url(key)
        destination = sc.cached_key_path(cache_root, key)
        print(f"Caching hosted Parquet {position:,}/{len(keys_to_requests):,}: {url}")
        try:
            sc.atomic_download(url, destination)
        except (OSError, requests.RequestException) as error:
            message = f"{url}: {error}"
            for request in keys_to_requests[key]:
                errors[request.row_index].append(message)
            continue
        requests_by_path[destination] = keys_to_requests[key]
        urls_by_path[destination] = url
    return requests_by_path, urls_by_path, errors


def _isoformat(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _result_frame(
    surveys: pd.DataFrame,
    matches: dict[int, sc.EmbeddingMatch],
    *,
    source: str,
    product: str,
    dimensions: int,
    errors: dict[int, list[str]],
) -> pd.DataFrame:
    embedding_columns = [f"embedding_{index:04d}" for index in range(int(dimensions))]
    embeddings = np.full((len(surveys), dimensions), np.nan, dtype=np.float32)
    rows: list[dict[str, Any]] = []
    for row_index, survey in surveys.iterrows():
        match = matches.get(int(row_index))
        metadata = {} if match is None else match.metadata
        file_metadata = dict(metadata.get("file_metadata") or {})
        if match is not None:
            embeddings[row_index] = match.embedding
        row_errors = [] if match is not None else list(errors.get(int(row_index), []))
        if match is None and not row_errors:
            row_errors.append("No hosted chip polygon covers the survey point")
        rows.append(
            {
                "survey_point_id": survey["survey_point_id"],
                "latitude": float(survey["latitude"]),
                "longitude": float(survey["longitude"]),
                "requested_datetime": survey["requested_datetime"],
                "alliance_label": survey["alliance_label"],
                "clay_status": "ok" if match is not None else "error",
                "clay_model_version": MODEL_VERSION,
                "clay_product": product,
                "clay_source": source,
                "clay_embedding_year": metadata.get("embedding_year"),
                "clay_embedding_month": metadata.get("embedding_month"),
                "clay_temporal_fallback": metadata.get("temporal_fallback"),
                "clay_partition_geohash": metadata.get("partition_geohash"),
                "clay_source_tile": metadata.get("source_tile")
                or file_metadata.get("uri"),
                "clay_chip_id": metadata.get("chips_id"),
                "clay_cell_id": metadata.get("cell_id"),
                "clay_stac_item_id": metadata.get("stac_item_id"),
                "clay_source_datetime": _isoformat(
                    metadata.get("datetime") or file_metadata.get("date")
                ),
                "clay_source_url": metadata.get("source_url"),
                "clay_chip_geometry_wkb": None if match is None else match.geometry_wkb,
                "clay_error": " | ".join(row_errors),
            }
        )
    metadata_frame = pd.DataFrame(rows, columns=CLAY_METADATA_COLUMNS)
    embedding_frame = pd.DataFrame(embeddings, columns=embedding_columns)
    return pd.concat([metadata_frame, embedding_frame], axis=1)


def generate_naip(
    surveys: pd.DataFrame,
    *,
    footprints_root: Path,
    state: str,
    available_years: Sequence[int],
    cache_root: Path,
    parquet_batch_size: int,
) -> pd.DataFrame:
    requested = pd.to_datetime(surveys["requested_datetime"], utc=True)
    year_attempts = {
        int(row_index): ordered_naip_years(int(target.year), available_years)
        for row_index, target in requested.items()
    }
    remaining = {int(row_index) for row_index in surveys.index}
    matches: dict[int, sc.EmbeddingMatch] = {}
    errors: dict[int, list[str]] = defaultdict(list)
    max_attempts = max((len(values) for values in year_attempts.values()), default=0)

    for attempt in range(max_attempts):
        active = [
            row_index
            for row_index in sorted(remaining)
            if attempt < len(year_attempts[row_index])
        ]
        if not active:
            break
        print(
            f"NAIP spatial fallback round {attempt + 1}/{max_attempts}: "
            f"{len(active):,} unresolved points"
        )
        rows_by_year: dict[int, list[int]] = defaultdict(list)
        for row_index in active:
            rows_by_year[year_attempts[row_index][attempt]].append(row_index)

        keys_to_requests: dict[str, list[sc.PointRequest]] = defaultdict(list)
        for year, row_indices in sorted(rows_by_year.items()):
            print(
                f"Joining {len(row_indices):,} survey points to {year} NAIP footprints"
            )
            candidates = sc.naip_tile_candidates(
                (
                    (
                        row_index,
                        float(surveys.loc[row_index, "longitude"]),
                        float(surveys.loc[row_index, "latitude"]),
                    )
                    for row_index in row_indices
                ),
                footprints_root=footprints_root,
                state=state,
                year=year,
            )
            for row_index in row_indices:
                row_candidates = candidates.get(row_index, [])
                if not row_candidates:
                    errors[row_index].append(
                        f"No {state.upper()} NAIP {year} footprint covers the "
                        "survey point"
                    )
                    continue
                survey = surveys.loc[row_index]
                requested_year = int(requested.iloc[row_index].year)
                if attempt > 0:
                    fallback = "nearest_spatially_available"
                elif year == requested_year:
                    fallback = "none"
                else:
                    fallback = "nearest_available"
                for tile in row_candidates:
                    key = sc.naip_parquet_key(
                        state, year, tile.filename, apfo=tile.apfo
                    )
                    keys_to_requests[key].append(
                        sc.PointRequest(
                            row_index=row_index,
                            longitude=float(survey["longitude"]),
                            latitude=float(survey["latitude"]),
                            request_metadata={
                                "embedding_year": year,
                                "embedding_month": None,
                                "temporal_fallback": fallback,
                                "partition_geohash": None,
                                "source_tile": tile.filename,
                            },
                        )
                    )

        requests_by_path, urls_by_path, download_errors = _download_requests(
            keys_to_requests, cache_root
        )
        for row_index, messages in download_errors.items():
            errors[row_index].extend(messages)
        round_matches = sc.match_embedding_parquets(
            requests_by_path,
            urls_by_path=urls_by_path,
            embedding_column="embeddings",
            dimensions=NAIP_DIMENSIONS,
            batch_size=parquet_batch_size,
        )
        matches.update(round_matches)
        remaining.difference_update(round_matches)
    return _result_frame(
        surveys,
        matches,
        source="naip",
        product="clay-v1-5-naip-2",
        dimensions=NAIP_DIMENSIONS,
        errors=errors,
    )


def generate_sentinel(
    surveys: pd.DataFrame,
    *,
    product: sc.SentinelProduct,
    cache_root: Path,
    parquet_batch_size: int,
) -> pd.DataFrame:
    requested = pd.to_datetime(surveys["requested_datetime"], utc=True)
    prefixes_by_row = {
        int(index): sc.geohash_prefixes_for_point(
            float(row.latitude), float(row.longitude)
        )
        for index, row in surveys.iterrows()
    }
    prefixes = sorted(
        {prefix for values in prefixes_by_row.values() for prefix in values}
    )
    available_by_prefix: dict[str, list[tuple[int, int]]] = {}
    for position, prefix in enumerate(prefixes, start=1):
        print(f"Listing LGND availability {position}/{len(prefixes)}: geohash={prefix}")
        available_by_prefix[prefix] = sc.available_sentinel_months(prefix, product)

    month_attempts: dict[int, list[tuple[int, int, tuple[str, ...]]]] = {}
    errors: dict[int, list[str]] = defaultdict(list)
    for row_index, survey in surveys.iterrows():
        target = requested.iloc[row_index]
        prefixes_by_month: dict[tuple[int, int], list[str]] = defaultdict(list)
        for prefix in prefixes_by_row[int(row_index)]:
            for year_month in available_by_prefix[prefix]:
                prefixes_by_month[year_month].append(prefix)
        ordered_months = sc.ordered_available_months(
            int(target.year), int(target.month), tuple(prefixes_by_month)
        )
        if not ordered_months:
            errors[int(row_index)].append(
                "No hosted Sentinel months are available for neighboring partitions"
            )
        month_attempts[int(row_index)] = [
            (year, month, tuple(sorted(prefixes_by_month[(year, month)])))
            for year, month in ordered_months
        ]

    remaining = {int(row_index) for row_index in surveys.index}
    matches: dict[int, sc.EmbeddingMatch] = {}
    max_attempts = max((len(values) for values in month_attempts.values()), default=0)
    for attempt in range(max_attempts):
        active = [
            row_index
            for row_index in sorted(remaining)
            if attempt < len(month_attempts[row_index])
        ]
        if not active:
            break
        print(
            f"Sentinel spatial fallback round {attempt + 1}/{max_attempts}: "
            f"{len(active):,} unresolved points"
        )
        partition_requests: dict[
            tuple[str, int, int], list[sc.PointRequest]
        ] = defaultdict(list)
        for row_index in active:
            year, month, month_prefixes = month_attempts[row_index][attempt]
            target = requested.iloc[row_index]
            if attempt > 0:
                fallback = "nearest_spatially_available"
            elif (year, month) == (int(target.year), int(target.month)):
                fallback = "none"
            elif (int(target.year), int(target.month)) < min(
                (value[0], value[1]) for value in month_attempts[row_index]
            ):
                fallback = "earliest_available"
            else:
                fallback = "nearest_available"
            survey = surveys.loc[row_index]
            for prefix in month_prefixes:
                partition_requests[(prefix, year, month)].append(
                    sc.PointRequest(
                        row_index=row_index,
                        longitude=float(survey["longitude"]),
                        latitude=float(survey["latitude"]),
                        request_metadata={
                            "embedding_year": year,
                            "embedding_month": month,
                            "temporal_fallback": fallback,
                            "partition_geohash": prefix,
                            "source_tile": None,
                        },
                    )
                )

        keys_to_requests: dict[str, list[sc.PointRequest]] = defaultdict(list)
        for position, ((prefix, year, month), point_requests) in enumerate(
            sorted(partition_requests.items()), start=1
        ):
            print(
                f"Resolving LGND partition {position:,}/{len(partition_requests):,}: "
                f"geohash={prefix}/year={year}/month={month:02d}"
            )
            keys = sc.sentinel_partition_keys(prefix, year, month, product)
            if not keys:
                message = (
                    f"No LGND Parquet for geohash={prefix}/year={year}/"
                    f"month={month:02d}"
                )
                for request in point_requests:
                    errors[request.row_index].append(message)
                continue
            for key in keys:
                keys_to_requests[key].extend(point_requests)

        requests_by_path, urls_by_path, download_errors = _download_requests(
            keys_to_requests, cache_root
        )
        for row_index, messages in download_errors.items():
            errors[row_index].extend(messages)
        round_matches = sc.match_embedding_parquets(
            requests_by_path,
            urls_by_path=urls_by_path,
            embedding_column="embedding",
            dimensions=product.dimensions,
            metadata_columns=("chips_id", "cell_id", "stac_item_id", "datetime"),
            batch_size=parquet_batch_size,
        )
        matches.update(round_matches)
        remaining.difference_update(round_matches)
    return _result_frame(
        surveys,
        matches,
        source="sentinel",
        product=product.name,
        dimensions=product.dimensions,
        errors=errors,
    )


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    sources = SOURCES if args.source == "all" else (args.source,)
    pending = [
        source
        for source in sources
        if args.overwrite or not output_path(args.output_root, source).exists()
    ]
    if not pending:
        print("All requested outputs already exist; use --overwrite to replace them")
        return

    surveys = prepare_surveys(eu.load_surveys(args.data_variant), args.limit)
    print(f"Loaded {len(surveys):,} labeled surveys ({args.data_variant})")
    failures: list[str] = []
    for source in pending:
        output = output_path(args.output_root, source)
        if source == "naip":
            embedding_size = NAIP_DIMENSIONS
            frame = generate_naip(
                surveys,
                footprints_root=args.naip_footprints_root,
                state=args.naip_state,
                available_years=args.naip_years,
                cache_root=args.cache_root,
                parquet_batch_size=args.parquet_batch_size,
            )
        else:
            product = sc.SENTINEL_PRODUCTS[args.sentinel_product]
            embedding_size = product.dimensions
            frame = generate_sentinel(
                surveys,
                product=product,
                cache_root=args.cache_root,
                parquet_batch_size=args.parquet_batch_size,
            )
        embedding_columns = [
            f"embedding_{index:04d}" for index in range(embedding_size)
        ]
        eu.save_embeddings(
            frame[CLAY_METADATA_COLUMNS],
            frame[embedding_columns].to_numpy(dtype=np.float32, copy=False),
            embedding_size,
            output,
            digits=4,
        )
        failed = int(frame["clay_status"].ne("ok").sum())
        print(f"Wrote {len(frame):,} {source} rows to {output} ({failed:,} failed)")
        if failed:
            failures.append(f"{source}: {failed:,}")

    if failures and not args.allow_missing:
        raise RuntimeError(
            "Hosted Clay lookup failures were written for inspection: "
            + ", ".join(failures)
            + ". Rerun after correcting them or pass --allow-missing."
        )


if __name__ == "__main__":
    main()
