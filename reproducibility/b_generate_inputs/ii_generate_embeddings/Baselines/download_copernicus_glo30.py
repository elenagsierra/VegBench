"""Download the Copernicus GLO-30 tiles needed by the cleaned surveys."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[4]
EMBEDDING_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERT_FEATURES_ROOT = REPO_ROOT / "reproducibility" / "expert_features"
PRODUCT_DIRECTORY = "copernicus_glo30"
BUCKET = "s3://copernicus-dem-30m"
AWS_REGION = "eu-central-1"
VRT_FILENAME = "copernicus_glo30.vrt"

sys.path.insert(0, str(EMBEDDING_ROOT))

import embedding_utils as eu  # noqa: E402

SURVEY_X_COLUMN, SURVEY_Y_COLUMN = eu.DEFAULT_METADATA_COLUMNS[1:3]


def tile_name(longitude: float, latitude: float) -> str:
    """Return the Copernicus 1-degree tile containing a WGS84 coordinate."""
    if not math.isfinite(longitude) or not math.isfinite(latitude):
        raise ValueError("Survey coordinates must be finite")
    if not -180 <= longitude < 180 or not -90 <= latitude < 90:
        raise ValueError(
            f"Survey coordinate is outside WGS84 bounds: ({longitude}, {latitude})"
        )
    west = math.floor(longitude)
    south = math.floor(latitude)
    northing = f"N{south:02d}" if south >= 0 else f"S{-south:02d}"
    easting = f"E{west:03d}" if west >= 0 else f"W{-west:03d}"
    return f"Copernicus_DSM_COG_10_{northing}_00_{easting}_00_DEM"


def required_tiles(surveys: pd.DataFrame) -> list[str]:
    """Return the sorted unique tiles needed by a survey table."""
    missing = [
        column
        for column in (SURVEY_X_COLUMN, SURVEY_Y_COLUMN)
        if column not in surveys
    ]
    if missing:
        raise ValueError(f"Survey table is missing columns: {', '.join(missing)}")
    coordinates = surveys[[SURVEY_X_COLUMN, SURVEY_Y_COLUMN]].apply(
        pd.to_numeric, errors="coerce"
    )
    if coordinates.isna().any(axis=None):
        raise ValueError("Survey coordinates must be finite numeric values")
    return sorted(
        {
            tile_name(longitude, latitude)
            for longitude, latitude in coordinates.itertuples(index=False, name=None)
        }
    )


def s3_uri(tile: str) -> str:
    return f"{BUCKET}/{tile}/{tile}.tif"


def _require_command(name: str) -> str:
    executable = shutil.which(name)
    if executable is None:
        raise RuntimeError(f"Required command is not available on PATH: {name}")
    return executable


def download_tiles(
    tiles: list[str], output_dir: Path, *, overwrite: bool = False
) -> list[Path]:
    """Download tiles anonymously and return their deterministic local paths."""
    aws = _require_command("aws")
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for index, tile in enumerate(tiles, start=1):
        destination = output_dir / f"{tile}.tif"
        paths.append(destination)
        if destination.is_file() and destination.stat().st_size > 0 and not overwrite:
            print(f"[{index}/{len(tiles)}] exists: {destination.name}")
            continue
        temporary = output_dir / f".{tile}.tif.part"
        if temporary.exists():
            temporary.unlink()
        print(f"[{index}/{len(tiles)}] downloading {tile}")
        subprocess.run(
            [
                aws,
                "s3",
                "cp",
                "--no-sign-request",
                "--region",
                AWS_REGION,
                s3_uri(tile),
                str(temporary),
            ],
            check=True,
        )
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise RuntimeError(f"AWS CLI produced an empty download for {tile}")
        temporary.replace(destination)
    return paths


def build_vrt(tile_paths: list[Path], product_dir: Path) -> Path:
    """Build an atomic, relocatable GDAL VRT over the downloaded COG tiles."""
    gdalbuildvrt = _require_command("gdalbuildvrt")
    if not tile_paths:
        raise ValueError("Cannot build a VRT without tiles")
    product_dir.mkdir(parents=True, exist_ok=True)
    vrt = product_dir / VRT_FILENAME
    temporary = product_dir / f".{Path(VRT_FILENAME).stem}.tmp.vrt"
    if temporary.exists():
        temporary.unlink()
    relative_tiles = [str(path.relative_to(product_dir)) for path in tile_paths]
    subprocess.run(
        [gdalbuildvrt, "-overwrite", str(temporary.name), *relative_tiles],
        check=True,
        cwd=product_dir,
    )
    if not temporary.is_file() or temporary.stat().st_size == 0:
        raise RuntimeError("gdalbuildvrt did not produce a VRT")
    temporary.replace(vrt)
    return vrt


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_download_manifest(
    path: Path, surveys_path: Path, tiles: list[str], vrt: Path
) -> None:
    values = {
        "dataset": "Copernicus DEM GLO-30 Public",
        "product_type": "digital_surface_model",
        "release": "2021",
        "source": "https://registry.opendata.aws/copernicus-dem/",
        "bucket": BUCKET,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "surveys": str(surveys_path.resolve()),
        "surveys_sha256": _sha256(surveys_path),
        "tile_count": len(tiles),
        "tiles": tiles,
        "vrt": vrt.name,
    }
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(values, file, indent=2, sort_keys=True)
        file.write("\n")
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surveys", type=Path, default=eu.DEFAULT_SURVEYS)
    parser.add_argument(
        "--expert-features-root",
        type=Path,
        default=DEFAULT_EXPERT_FEATURES_ROOT,
        help="Expert input root; defaults to <repo>/reproducibility/expert_features.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    surveys = pd.read_csv(
        args.surveys, usecols=[SURVEY_X_COLUMN, SURVEY_Y_COLUMN]
    )
    tiles = required_tiles(surveys)
    product_dir = args.expert_features_root / PRODUCT_DIRECTORY
    print(f"Resolved {len(surveys):,} surveys to {len(tiles):,} unique tiles")
    if args.dry_run:
        for tile in tiles:
            print(s3_uri(tile))
        return

    tile_paths = download_tiles(
        tiles, product_dir / "tiles", overwrite=args.overwrite
    )
    vrt = build_vrt(tile_paths, product_dir)
    write_download_manifest(
        product_dir / "download_manifest.json", args.surveys, tiles, vrt
    )
    print(f"Wrote {vrt}")


if __name__ == "__main__":
    main()
