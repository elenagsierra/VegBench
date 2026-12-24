"""Download annual OlmoEarth v1.3 survey-pixel embeddings from Source Cooperative."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_variants import FIXED_DATE, add_data_variant_argument, embeddings_root  # noqa: E402
from point_workflow import (  # noqa: E402
    feature_columns, read_existing,
    report_coverage, save_rows, successful_ids,
)
from source_cooperative import AnnualEmbeddings, PRODUCT, STORE_URL  # noqa: E402


from benchmark_inputs import DEFAULT_SURVEYS, load_surveys
DEFAULT_BENCHMARK = DEFAULT_SURVEYS


def prepare_points(path: Path, variant: str) -> pd.DataFrame:
    points = load_surveys(data_variant=variant, path=path)
    if variant == "fixed":
        points["embedding_year"] = pd.Timestamp(FIXED_DATE).year
    else:
        points["embedding_year"] = pd.to_datetime(
            points.SurveyDate, utc=True, format="mixed", errors="raise"
        ).dt.year
    return points


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_variant_argument(parser)
    parser.set_defaults(data_variant="fixed")
    parser.add_argument("--benchmark", type=Path, default=Path(os.environ.get("VEGBENCH_SURVEYS_CSV", DEFAULT_BENCHMARK)), help="Survey CSV (default: %(default)s)")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dimensions", type=int, choices=(64, 128), default=128)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--limit", type=int, help="Attempt at most this many pending points")
    parser.add_argument("--overwrite", action="store_true", help="Recompute selected IDs, preserving other rows")
    parser.add_argument("--check-only", action="store_true", help="Check local coverage without contacting Source Cooperative")
    args = parser.parse_args(argv)
    if args.checkpoint_every < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Checkpoint interval and limit must be positive")
    model = "OlmoEarth_V1_3" + ("_64D" if args.dimensions == 64 else "")
    output = args.output or embeddings_root(REPO_ROOT, args.data_variant) / model / "global/embeddings.parquet"
    points = prepare_points(args.benchmark, args.data_variant)
    existing = read_existing(output, args.dimensions)
    policy = {
        "olmoearth_product": PRODUCT, "olmoearth_source": STORE_URL,
        "olmoearth_sampling": "survey_pixel", "data_variant": args.data_variant,
        "olmoearth_dimensions": args.dimensions,
    }
    if not existing.empty:
        for column, value in policy.items():
            if column not in existing or not existing[column].eq(value).all():
                raise ValueError(f"Existing output has incompatible {column}; choose a separate --output")
        for column in ("embedding_year", "longitude", "latitude"):
            if column not in existing:
                raise ValueError(f"Existing output is missing {column}")
            overlap = existing[["survey_point_id", column]].merge(
                points[["survey_point_id", column]], on="survey_point_id", suffixes=("_old", "_new")
            )
            if not overlap[f"{column}_old"].eq(overlap[f"{column}_new"]).all():
                raise ValueError(f"Existing output has different {column}; choose a separate --output")
    report = output.with_suffix(".missing.csv")
    if args.check_only:
        raise SystemExit(1 if report_coverage(points, existing, args.dimensions, report) else 0)
    pending = points if args.overwrite else points.loc[
        ~points.survey_point_id.isin(successful_ids(existing, args.dimensions))
    ]
    if args.limit:
        pending = pending.iloc[:args.limit]
    client = AnnualEmbeddings(args.dimensions) if not pending.empty else None
    rows = []
    for point in tqdm(pending.to_dict("records"), desc="OlmoEarth v1.3"):
        result = {**point, **policy, "olmoearth_status": "error", "olmoearth_error": ""}
        vector = np.full(args.dimensions, np.nan, dtype=np.float32)
        try:
            vector, metadata = client.sample(
                float(point["longitude"]), float(point["latitude"]), int(point["embedding_year"])
            )
            result.update(metadata, olmoearth_status="ok")
        except Exception as error:  # Retain errors for retries and the coverage report.
            result["olmoearth_error"] = f"{type(error).__name__}: {error}"
        result.update(zip(feature_columns(args.dimensions), vector.tolist()))
        rows.append(result)
        if len(rows) >= args.checkpoint_every:
            existing = save_rows(output, existing, rows)
            rows = []
    existing = save_rows(output, existing, rows)
    missing = report_coverage(points, existing, args.dimensions, report)
    if missing and args.limit is None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
