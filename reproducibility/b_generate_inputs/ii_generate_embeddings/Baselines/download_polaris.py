"""Download the POLARIS soil-property tiles needed by the cleaned surveys."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[4]
EMBEDDING_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERT_FEATURES_ROOT = REPO_ROOT / "reproducibility" / "expert_features"
PRODUCT_DIRECTORY = "polaris"
BASE_URL = "http://hydrology.cee.duke.edu/POLARIS/PROPERTIES/v1.0"
VARIABLES = ("clay", "sand", "silt", "ph", "om", "bd", "ksat", "theta_s", "alpha", "n")
DEPTHS = ("0_5", "5_15", "15_30", "30_60")
STATISTIC = "mean"

sys.path.insert(0, str(EMBEDDING_ROOT))

import embedding_utils as eu

SURVEY_X_COLUMN, SURVEY_Y_COLUMN = eu.DEFAULT_METADATA_COLUMNS[1:3]


def tile_name(longitude: float, latitude: float) -> str:
    """Return the POLARIS one-degree tile containing a WGS84 coordinate."""
    if not math.isfinite(longitude) or not math.isfinite(latitude):
        raise ValueError("Survey coordinates must be finite")
    if not -180 <= longitude < 180 or not -90 <= latitude < 90:
        raise ValueError(
            f"Survey coordinate is outside WGS84 bounds: ({longitude}, {latitude})"
        )
    west = math.floor(longitude)
    south = math.floor(latitude)
    return f"lat{south}{south + 1}_lon{west}{west + 1}.tif"


def required_tiles(surveys: pd.DataFrame) -> list[str]:
    """Return the sorted unique tiles needed by a survey table."""
    missing = [
        column for column in (SURVEY_X_COLUMN, SURVEY_Y_COLUMN) if column not in surveys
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


def layer_name(variable: str, depth: str) -> str:
    return f"polaris_{variable}_{STATISTIC}_{depth}"


def tile_url(variable: str, depth: str, tile: str) -> str:
    return f"{BASE_URL}/{variable}/{STATISTIC}/{depth}/{tile}"


def _download(url: str, destination: Path, overwrite: bool) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size > 0 and not overwrite:
        return destination
    temporary = destination.with_name(f".{destination.name}.part")
    if temporary.exists():
        temporary.unlink()
    request = Request(url, headers={"User-Agent": "VegBench POLARIS downloader"})
    try:
        with urlopen(request, timeout=120) as response, temporary.open("wb") as file:
            shutil.copyfileobj(response, file)
        if temporary.stat().st_size == 0:
            raise RuntimeError(f"Downloaded an empty file from {url}")
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def download_tiles(
    tiles: list[str], product_dir: Path, *, workers: int = 4, overwrite: bool = False
) -> dict[tuple[str, str], list[Path]]:
    """Download all configured layers, skipping existing non-empty files."""
    jobs: list[tuple[str, str, str, Path]] = []
    layers: dict[tuple[str, str], list[Path]] = {}
    for variable in VARIABLES:
        for depth in DEPTHS:
            layer_paths = [
                product_dir / "tiles" / variable / STATISTIC / depth / tile
                for tile in tiles
            ]
            layers[(variable, depth)] = layer_paths
            jobs.extend(
                (variable, depth, tile, path) for tile, path in zip(tiles, layer_paths)
            )

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _download, tile_url(variable, depth, tile), path, overwrite
            ): path
            for variable, depth, tile, path in jobs
        }
        for index, future in enumerate(as_completed(futures), start=1):
            path = future.result()
            print(f"[{index}/{len(jobs)}] ready: {path.relative_to(product_dir)}")
    return layers


def build_vrts(
    layers: dict[tuple[str, str], list[Path]], product_dir: Path
) -> list[Path]:
    """Build one VRT mosaic for each variable and depth."""
    gdalbuildvrt = shutil.which("gdalbuildvrt")
    if gdalbuildvrt is None:
        raise RuntimeError("Required command is not available on PATH: gdalbuildvrt")
    vrt_dir = product_dir / "vrts"
    vrt_dir.mkdir(parents=True, exist_ok=True)
    vrts: list[Path] = []
    for (variable, depth), tile_paths in layers.items():
        vrt = vrt_dir / f"{layer_name(variable, depth)}.vrt"
        temporary = vrt.with_name(f".{vrt.stem}.tmp.vrt")
        temporary.unlink(missing_ok=True)
        relative_tiles = [
            str(Path("..") / path.relative_to(product_dir)) for path in tile_paths
        ]
        subprocess.run(
            [gdalbuildvrt, "-overwrite", temporary.name, *relative_tiles],
            check=True,
            cwd=vrt_dir,
        )
        temporary.replace(vrt)
        vrts.append(vrt)
    return vrts


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_download_manifest(
    path: Path, surveys_path: Path, tiles: list[str], vrts: list[Path]
) -> None:
    values = {
        "dataset": "POLARIS soil properties v1.0",
        "source": BASE_URL,
        "downloaded_at": datetime.now(UTC).isoformat(),
        "surveys": str(surveys_path.resolve()),
        "surveys_sha256": _sha256(surveys_path),
        "variables": list(VARIABLES),
        "depths": list(DEPTHS),
        "statistic": STATISTIC,
        "tile_count_per_layer": len(tiles),
        "download_count": len(tiles) * len(VARIABLES) * len(DEPTHS),
        "tiles": tiles,
        "vrts": [str(vrt.relative_to(path.parent)) for vrt in vrts],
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
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    return args


def main() -> None:
    args = parse_args()
    surveys = eu.load_surveys('fixed', path=args.surveys)
    tiles = required_tiles(surveys)
    urls = [
        tile_url(variable, depth, tile)
        for variable in VARIABLES
        for depth in DEPTHS
        for tile in tiles
    ]
    print(
        f"Resolved {len(surveys):,} surveys to {len(tiles):,} tiles, "
        f"{len(VARIABLES) * len(DEPTHS):,} layers, and {len(urls):,} downloads"
    )
    if args.dry_run:
        for url in urls:
            print(url)
        return

    product_dir = args.expert_features_root / PRODUCT_DIRECTORY
    layers = download_tiles(
        tiles, product_dir, workers=args.workers, overwrite=args.overwrite
    )
    vrts = build_vrts(layers, product_dir)
    write_download_manifest(
        product_dir / "download_manifest.json", args.surveys, tiles, vrts
    )
    print(f"Wrote {len(vrts)} VRTs beneath {product_dir / 'vrts'}")


if __name__ == "__main__":
    main()
