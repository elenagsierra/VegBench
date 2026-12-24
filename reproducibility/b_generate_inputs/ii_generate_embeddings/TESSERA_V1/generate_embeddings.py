"""Sample hosted TESSERA v1 annual embeddings at VegCamp survey points."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from geotessera import GeoTessera
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[4]
EMBEDDING_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EMBEDDING_ROOT))

from data_variants import FIXED_DATE, add_data_variant_argument  # noqa: E402
from data_variants import embeddings_root  # noqa: E402
import embedding_utils as eu  # noqa: E402

MODEL_NAME = "TESSERA_V1"
DATASET_VERSION = "v1"
DATASET_VARIANT = "vultr"
EMBEDDING_SIZE = 128

TESSERA_METADATA_COLUMNS = eu.DEFAULT_METADATA_COLUMNS + ["embedding_year"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_variant_argument(parser)
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "Output Parquet; defaults to "
            "embeddings_<data-variant>/TESSERA_V1/embeddings.parquet."
        ),
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        help=(
            "GeoTessera registry and embedding cache. Defaults to "
            "GEOTESSERA_CACHE_ROOT or the selected variant's "
            "TESSERA_V1/tessera_cache directory."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.output = args.output or (
        embeddings_root(REPO_ROOT, args.data_variant)
        / MODEL_NAME
        / "embeddings.parquet"
    )
    configured_cache = os.environ.get("GEOTESSERA_CACHE_ROOT")
    args.cache_root = args.cache_root or (
        Path(configured_cache).expanduser()
        if configured_cache
        else embeddings_root(REPO_ROOT, args.data_variant)
        / MODEL_NAME
        / "tessera_cache"
    )
    return args


def closest_available_year(year: int, available_years: Sequence[int]) -> int:
    if not available_years:
        raise ValueError("GeoTessera reports no available embedding years")
    return min(
        sorted(int(value) for value in available_years),
        key=lambda value: (abs(value - year), value),
    )


def prepare_surveys(
    surveys: pd.DataFrame,
    data_variant: str,
    available_years: Sequence[int],
) -> pd.DataFrame:
    surveys = surveys.reset_index(drop=True)
    requested = pd.to_datetime(
        surveys["requested_datetime"], errors="raise", utc=True
    )
    available = sorted({int(year) for year in available_years})
    if data_variant == "fixed":
        fixed_year = pd.Timestamp(FIXED_DATE).year
        if fixed_year not in available:
            raise ValueError(
                f"Fixed embedding year {fixed_year} is unavailable; "
                f"GeoTessera offers {available}"
            )
        embedding_years = pd.Series(fixed_year, index=surveys.index, dtype=int)
    elif data_variant == "coregistered":
        embedding_years = requested.dt.year.map(
            lambda year: closest_available_year(int(year), available)
        )
    else:
        raise ValueError(f"Unsupported data variant: {data_variant}")

    return pd.DataFrame(
        {
            "survey_point_id": surveys["survey_point_id"].astype(str),
            "latitude": surveys["latitude"].astype(float),
            "longitude": surveys["longitude"].astype(float),
            "embedding_year": embedding_years.astype(int),
            "alliance_label": surveys["alliance_label"],
        }
    )


def create_client(cache_root: Path) -> Any:
    cache_root = cache_root.expanduser().resolve()
    cache_dir = cache_root / "registry"
    embeddings_dir = cache_root / "embeddings"
    cache_dir.mkdir(parents=True, exist_ok=True)
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    return GeoTessera(
        dataset_version=DATASET_VERSION,
        dataset_variant=DATASET_VARIANT,
        cache_dir=cache_dir,
        embeddings_dir=embeddings_dir,
    )


def sample_embeddings(surveys: pd.DataFrame, client: Any) -> np.ndarray:
    output = np.empty((len(surveys), EMBEDDING_SIZE), dtype=np.float32)
    for year, group in surveys.groupby("embedding_year", sort=True):
        coordinates = list(
            zip(group["longitude"].astype(float), group["latitude"].astype(float))
        )
        print(f"Sampling {len(group):,} points from the {int(year)} embedding layer")
        sampled = np.asarray(
            client.sample_embeddings_at_points(coordinates, year=int(year)),
            dtype=np.float32,
        )
        expected = (len(group), EMBEDDING_SIZE)
        if sampled.shape != expected:
            raise ValueError(
                f"GeoTessera returned {sampled.shape} for year {year}; expected {expected}"
            )
        # GeoTessera represents missing tiles, failed tile reads, and
        # out-of-bounds point samples with NaN rows.
        missing = ~np.isfinite(sampled).all(axis=1)
        if missing.any():
            examples = group.loc[missing, "survey_point_id"].head(5).tolist()
            raise ValueError(
                f"GeoTessera could not sample {int(missing.sum()):,} surveys "
                f"in {year}; examples: {examples}"
            )
        output[group.index.to_numpy()] = sampled
    return output


def main() -> None:
    args = parse_args()
    if args.output.exists() and not args.overwrite:
        print(f"Output already exists: {args.output}; use --overwrite to replace it")
        return

    client = create_client(args.cache_root)
    available_years = sorted(
        int(year) for year in client.registry.get_available_years()
    )
    print(
        f"Using TESSERA {DATASET_VERSION}/{DATASET_VARIANT}; "
        f"available years={available_years}"
    )
    surveys = prepare_surveys(
        eu.load_surveys(args.data_variant),
        args.data_variant,
        available_years,
    )
    embeddings = sample_embeddings(surveys, client)
    eu.save_embeddings(
        surveys[TESSERA_METADATA_COLUMNS],
        embeddings,
        EMBEDDING_SIZE,
        args.output,
        digits=3,
    )
    print(f"Wrote {len(surveys):,} embeddings to {args.output}")


if __name__ == "__main__":
    main()
