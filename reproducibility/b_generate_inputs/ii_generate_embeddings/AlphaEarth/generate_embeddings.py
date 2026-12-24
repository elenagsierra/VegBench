"""Download annual AlphaEarth embeddings for labeled survey points."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import ee
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[4]
EMBEDDING_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EMBEDDING_ROOT))

from data_variants import add_data_variant_argument  # noqa: E402
from data_variants import embeddings_root  # noqa: E402
import embedding_utils as eu  # noqa: E402

COLLECTION = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
BANDS = [f"A{index:02d}" for index in range(64)]
ATTRIBUTION = (
    "The AlphaEarth Foundations Satellite Embedding dataset is produced by "
    "Google and Google DeepMind."
)

BASE_COLUMNS = eu.DEFAULT_METADATA_COLUMNS + [
    "requested_datetime",
    "embedding_year",
    "alphaearth_status",
    "alphaearth_embedding_file",
    "alphaearth_collection",
    "alphaearth_dataset_version",
    "alphaearth_model_version",
    "alphaearth_pooling_size_m",
    "alphaearth_pixel_size_m",
    "alphaearth_crs",
    "alphaearth_utm_zone",
    "alphaearth_attribution",
    "alphaearth_error",
]
RESULT_COLUMNS = [
    "survey_point_id",
    "embedding_year",
    "alphaearth_status",
    "alphaearth_dataset_version",
    "alphaearth_model_version",
    "alphaearth_error",
    *BANDS,
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_variant_argument(parser)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--project", required=True, help="Earth Engine project ID")
    parser.add_argument("--batch-size", type=int, default=500)
    reuse = parser.add_mutually_exclusive_group()
    reuse.add_argument(
        "--resume",
        dest="overwrite",
        action="store_false",
        help="Reuse valid rows from an existing output (the default).",
    )
    reuse.add_argument(
        "--overwrite",
        action="store_true",
        help="Download all embeddings again, replacing the existing output.",
    )
    parser.set_defaults(overwrite=False)
    args = parser.parse_args(argv)
    default_root = embeddings_root(REPO_ROOT, args.data_variant) / "alphaearth"
    args.output = args.output or default_root / "alphaearth_embeddings.parquet"
    args.manifest = args.manifest or default_root / "embedding_manifest.csv"
    return args


def utm_metadata(
    longitude: pd.Series, latitude: pd.Series
) -> tuple[pd.Series, pd.Series]:
    zones = ((longitude + 180) // 6 + 1).clip(1, 60).astype(int)
    hemispheres = latitude.ge(0).map({True: "N", False: "S"})
    zone_labels = zones.astype(str) + hemispheres
    epsg = zones + latitude.ge(0).map({True: 32600, False: 32700})
    return zone_labels, "EPSG:" + epsg.astype(str)


def prepare_surveys(data_variant: str = "coregistered") -> pd.DataFrame:
    surveys = eu.load_surveys(data_variant)
    requested_dates = pd.to_datetime(
        surveys["requested_datetime"], errors="raise", utc=True
    )
    years = requested_dates.dt.year.astype(int)
    requested = requested_dates.map(lambda value: value.isoformat())
    zones, crs = utm_metadata(surveys["longitude"], surveys["latitude"])

    return pd.DataFrame(
        {
            "survey_point_id": surveys["survey_point_id"],
            "latitude": surveys["latitude"],
            "longitude": surveys["longitude"],
            "requested_datetime": requested,
            "embedding_year": years.clip(lower=2017),
            "alliance_label": surveys["alliance_label"],
            "alphaearth_crs": crs,
            "alphaearth_utm_zone": zones,
        }
    )


def load_existing(output: Path, surveys: pd.DataFrame) -> pd.DataFrame:
    if not output.exists():
        return pd.DataFrame(columns=RESULT_COLUMNS)

    existing = pd.read_parquet(output)
    required = set(RESULT_COLUMNS)
    if not required.issubset(existing.columns):
        raise ValueError(f"Existing output has an incompatible schema: {output}")

    expected_year = surveys.set_index("survey_point_id")["embedding_year"]
    existing = existing[existing["survey_point_id"].isin(expected_year.index)].copy()
    existing = existing[
        existing["embedding_year"].eq(existing["survey_point_id"].map(expected_year))
    ]
    return existing[RESULT_COLUMNS]


def initialize_earth_engine(project: str) -> None:
    try:
        ee.Initialize(project=project)
    except ee.EEException as error:
        raise RuntimeError(
            "Earth Engine authentication failed; run `earthengine authenticate`"
        ) from error


def collection_metadata(images: ee.ImageCollection) -> tuple[str, str]:
    dataset_versions = (
        images.aggregate_array("DATASET_VERSION").distinct().sort().getInfo()
    )
    model_versions = images.aggregate_array("MODEL_VERSION").distinct().sort().getInfo()
    return json.dumps(dataset_versions), json.dumps(model_versions)


def sample_batch(batch: pd.DataFrame) -> pd.DataFrame:
    year = int(batch["embedding_year"].iloc[0])
    zone = batch["alphaearth_utm_zone"].iloc[0]
    images = (
        ee.ImageCollection(COLLECTION)
        .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        .filter(ee.Filter.eq("UTM_ZONE", zone))
    )
    dataset_version, model_version = collection_metadata(images)
    first_image = ee.Image(images.first())
    image = images.mosaic().select(BANDS)

    features = [
        ee.Feature(
            ee.Geometry.Point([row.longitude, row.latitude]),
            {"survey_point_id": row.survey_point_id},
        )
        for row in batch.itertuples()
    ]
    sampled = image.reduceRegions(
        collection=ee.FeatureCollection(features),
        reducer=ee.Reducer.first(),
        scale=10,
        crs=first_image.select(BANDS[0]).projection(),
        tileScale=4,
    )
    properties_by_id = {
        feature["properties"]["survey_point_id"]: feature["properties"]
        for feature in sampled.getInfo()["features"]
    }

    rows = []
    for survey in batch.itertuples():
        properties = properties_by_id.get(survey.survey_point_id, {})
        missing = [band for band in BANDS if properties.get(band) is None]
        row = {
            "survey_point_id": survey.survey_point_id,
            "embedding_year": year,
            "alphaearth_status": "error" if missing else "ok",
            "alphaearth_dataset_version": dataset_version,
            "alphaearth_model_version": model_version,
            "alphaearth_error": "Missing embedding pixel" if missing else "",
        }
        row.update({band: properties.get(band) for band in BANDS})
        rows.append(row)
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)


def save_outputs(
    surveys: pd.DataFrame,
    results: pd.DataFrame,
    output: Path,
    manifest: Path,
) -> None:
    frame = surveys.merge(
        results, on=["survey_point_id", "embedding_year"], how="inner"
    )
    frame["alphaearth_embedding_file"] = "alphaearth/alphaearth_embeddings.parquet"
    frame["alphaearth_collection"] = COLLECTION
    frame["alphaearth_pooling_size_m"] = 0.0
    frame["alphaearth_pixel_size_m"] = 10.0
    frame["alphaearth_attribution"] = ATTRIBUTION
    frame = frame[BASE_COLUMNS + BANDS]
    frame[BANDS] = frame[BANDS].astype("float32")

    output.parent.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output.with_suffix(output.suffix + ".tmp")
    temporary_manifest = manifest.with_suffix(manifest.suffix + ".tmp")
    frame.to_parquet(temporary_output, engine="pyarrow", index=False)
    frame[BASE_COLUMNS].to_csv(temporary_manifest, index=False)
    temporary_output.replace(output)
    temporary_manifest.replace(manifest)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")

    surveys = prepare_surveys(args.data_variant)
    results = (
        load_existing(args.output, surveys)
        if not args.overwrite
        else pd.DataFrame(columns=RESULT_COLUMNS)
    )
    completed_ids = set(
        results.loc[
            results["alphaearth_status"].eq("ok") & results[BANDS].notna().all(axis=1),
            "survey_point_id",
        ]
    )
    missing = surveys[~surveys["survey_point_id"].isin(completed_ids)]
    print(f"Reusing {len(completed_ids):,} embeddings; downloading {len(missing):,}")

    if not missing.empty:
        initialize_earth_engine(args.project)

    processed = 0
    for _, group in missing.groupby(
        ["embedding_year", "alphaearth_utm_zone"], sort=True
    ):
        for start in range(0, len(group), args.batch_size):
            batch = group.iloc[start : start + args.batch_size]
            new_results = sample_batch(batch)
            results = pd.concat(
                [
                    results[
                        ~results["survey_point_id"].isin(new_results["survey_point_id"])
                    ],
                    new_results,
                ],
                ignore_index=True,
            )
            save_outputs(surveys, results, args.output, args.manifest)
            processed += len(batch)
            print(f"Downloaded {processed:,}/{len(missing):,}")

    failures = results[results["alphaearth_status"].ne("ok")]
    if not failures.empty:
        raise RuntimeError(f"{len(failures):,} embeddings failed; rerun to retry them")
    print(f"Wrote {len(results):,} embeddings to {args.output}")


if __name__ == "__main__":
    main()
