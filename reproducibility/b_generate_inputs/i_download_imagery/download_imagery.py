"""Download benchmark patches through Earth Engine; run --help for usage.

Input x/y are EPSG:3310 meters. Fixed mode uses every benchmark row;
coregistered mode uses survey dates from 2017 onward. Only finished patches
are downloaded, and successful downloads are reused through manifest.csv.
"""

import argparse
import calendar
import csv
import hashlib
import json
import math
import os
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from threading import Lock
from itertools import islice
from pathlib import Path

from pyproj import Transformer

HERE = Path(__file__).resolve().parent
DEFAULT_BENCHMARK = HERE.parents[1] / "a_make_benchmark/ii_split/benchmark.csv"
FIXED_DATE = date(2018, 6, 15)
CRS = "EPSG:3310"
NODATA = -9999
# Change this when sampling, grids, masking, or output units change.
CACHE_VERSION = 1
GRIDS = {"sentinel": (224, 10), "naip": (224, 0.6), "hls": (224, 30), "landsat": (224, 30)}
SENTINEL_BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]
HLS_BANDS = ["blue", "green", "red", "nir", "swir1", "swir2"]
LANDSAT_BANDS = ["blue", "green", "red", "nir08", "swir16", "swir22"]
MANIFEST_COLUMNS = [
    "mode", "SurveyID", "SurveyDate", "split", "target_date", "source",
    "tile_key", "path", "status", "scene_ids", "acquisition_dates", "bands",
    "error",
]


def shift_months(day, months):
    """Add calendar months, clamping the day at the end of the new month."""
    year, month = divmod(day.year * 12 + day.month - 1 + months, 12)
    month += 1
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


def select_hls_sequence(candidates, target):
    """Find four dates closest to target -6/-2/+2/+6 months.

    Each candidate has an id and ISO date. Dynamic programming keeps the best
    sequence ending at each candidate, so a locally close date cannot hide a
    valid sequence. Actual consecutive dates must be 1–6 calendar months apart.
    """
    candidates = sorted(candidates, key=lambda item: (item["date"], item["id"]))
    dates = [date.fromisoformat(item["date"]) for item in candidates]
    states = {i: (abs((day - shift_months(target, -6)).days), [i])
              for i, day in enumerate(dates)}
    for offset in (-2, 2, 6):
        next_states = {}
        desired = shift_months(target, offset)
        for i, day in enumerate(dates):
            previous = [
                (cost + abs((day - desired).days), path + [i])
                for j, (cost, path) in states.items()
                if shift_months(dates[j], 1) <= day <= shift_months(dates[j], 6)
            ]
            if previous:
                next_states[i] = min(previous)
        states = next_states
    if not states:
        raise ValueError("No four qualifying HLS dates with 1–6 month gaps")
    _, indexes = min(states.values())
    return [candidates[i] for i in indexes]


def load_surveys(path, mode):
    """Read the split benchmark without changing labels or split membership."""
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"SurveyID", "x", "y"}
        if mode == "coregistered":
            required.add("SurveyDate")
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing benchmark columns: {sorted(missing)}")
        rows = list(reader)
    selected, seen = [], set()
    skipped = {"before_2017": 0, "missing_or_invalid_date": 0}
    for row in rows:
        survey_id = row["SurveyID"].strip()
        if not survey_id or survey_id in seen:
            raise ValueError(f"Empty or duplicate SurveyID: {survey_id!r}")
        seen.add(survey_id)
        target = FIXED_DATE
        if mode == "coregistered":
            try:
                target = date.fromisoformat(row["SurveyDate"][:10])
            except ValueError:
                skipped["missing_or_invalid_date"] += 1
                continue
            if target.year < 2017:
                skipped["before_2017"] += 1
                continue
        row["x"], row["y"] = float(row["x"]), float(row["y"])
        if not all(math.isfinite(row[key]) for key in ("x", "y")):
            raise ValueError(f"Invalid coordinates for {survey_id}")
        row["target_date"] = target
        selected.append(row)
    return selected, skipped


def tile_key(row, source):
    # IDs and splits do not affect imagery: identical requests share one file.
    request = [CACHE_VERSION, source, row["x"], row["y"], row["target_date"].isoformat()]
    return hashlib.sha256(json.dumps(request).encode()).hexdigest()[:24]


def download_grid(row, source):
    size, scale = GRIDS[source]
    half = size * scale / 2
    return {
        "crs": CRS,
        "crs_transform": [scale, 0, row["x"] - half, 0, -scale, row["y"] + half],
        "dimensions": [size, size],
        "format": "GEO_TIFF",
        "filePerBand": False,
    }


def patch_region(ee, params):
    scale, _, left, _, _, top = params["crs_transform"]
    size = params["dimensions"][0]
    return ee.Geometry.Rectangle(
        [left, top - size * scale, left + size * scale, top],
        proj=CRS, geodesic=False,
    )


def scene_metadata(ee, collection):
    return ee.Dictionary({
        "ids": collection.aggregate_array("_id"),
        "times": collection.aggregate_array("system:time_start"),
    }).getInfo()


def prepare_patch(ee, row, source):
    """Return one server-side image and its provenance, without downloading scenes."""
    target = row["target_date"]
    point = ee.Geometry.Point([row["longitude"], row["latitude"]])
    params = download_grid(row, source)
    region = patch_region(ee, params)

    def tag_distance(image):
        image = ee.Image(image)
        distance = ee.Date(image.get("system:time_start")).difference(
            ee.Date(target.isoformat()), "day"
        ).abs()
        return image.set("_distance", distance).set("_id", image.get("system:id"))

    if source == "naip":
        collection = (ee.ImageCollection("USDA/NAIP/DOQQ")
                      .filterBounds(point).map(tag_distance).sort("_distance").limit(1))
        metadata = scene_metadata(ee, collection)
        if not metadata["ids"]:
            raise ValueError("No NAIP coverage")
        image = ee.Image(collection.first())
        available = image.bandNames().getInfo()
        bands = ["R", "G", "B"] + (["N"] if "N" in available else [])
        image = image.select(bands).toInt16()
    elif source == "landsat":
        # Choose the closest acquisition before masking; never composite scenes
        # or substitute a more distant date because it has fewer clouds.
        collection = (ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").filterBounds(point)
                      .merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2").filterBounds(point))
                      .map(tag_distance).sort("_distance").limit(1))
        metadata = scene_metadata(ee, collection)
        if not metadata["ids"]:
            raise ValueError("No Landsat 8/9 coverage")
        scene = ee.Image(collection.first())
        clear = scene.select("QA_PIXEL").bitwiseAnd(0b111111).eq(0)
        unsaturated = scene.select("QA_RADSAT").eq(0)
        bands = LANDSAT_BANDS
        image = (scene.select(["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"], bands)
                 .multiply(0.0000275).add(-0.2)
                 .updateMask(clear).updateMask(unsaturated).toFloat())
    elif source == "sentinel":
        def mask_sentinel(image):
            scl = image.select("SCL")
            clear = scl.remap([0, 1, 3, 8, 9, 10, 11], [0] * 7, 1)
            return image.select(SENTINEL_BANDS).updateMask(clear)

        # A single bounded search and at most three scenes; one finished composite.
        collection = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
                      .filterBounds(point)
                      .filterDate((target - timedelta(days=90)).isoformat(),
                                  (target + timedelta(days=91)).isoformat())
                      .filter(ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", 80))
                      .map(tag_distance).sort("_distance").limit(3))
        metadata = scene_metadata(ee, collection)
        if not metadata["ids"]:
            raise ValueError("No Sentinel-2 scenes within 90 days")
        bands = SENTINEL_BANDS
        image = collection.map(mask_sentinel).median().multiply(0.0001).toFloat()
    else:
        return prepare_hls(ee, target, point, params, region)
    metadata["bands"] = bands
    return image.unmask(NODATA, sameFootprint=False), params, metadata


def prepare_hls(ee, target, point, params, region):
    """Use HLS v2 L30 + S30 observations, six bands and four actual dates."""
    width, height = params["dimensions"]
    # Budget for all six coverage bands, with headroom for region rasterization.
    # Keep the exact download grid rather than coarsening with bestEffort.
    max_pixels = 2 * width * height * len(HLS_BANDS)

    def prepare(image, inputs):
        # Earth Engine's HLS catalog already provides reflectance units.
        reflectance = image.select(inputs, HLS_BANDS)
        qa = image.select("Fmask")
        cloud = qa.bitwiseAnd((1 << 1) | (1 << 3)).neq(0)
        coverage = reflectance.mask().unmask(0, sameFootprint=False).reduceRegion(
            reducer=ee.Reducer.mean(), geometry=region, crs=CRS,
            crsTransform=params["crs_transform"], maxPixels=max_pixels,
        ).values().reduce(ee.Reducer.min())
        cloudy = cloud.unmask(0, sameFootprint=False).reduceRegion(
            reducer=ee.Reducer.mean(), geometry=region, crs=CRS,
            crsTransform=params["crs_transform"], maxPixels=max_pixels,
        ).get("Fmask")
        return (reflectance.updateMask(cloud.Not())
                .copyProperties(image, ["system:time_start"])
                .set("_id", image.get("system:id"))
                .set("_coverage", coverage).set("_cloud", cloudy))

    def collection(name, inputs):
        return (ee.ImageCollection(f"NASA/HLS/{name}/v002").filterBounds(point)
                .filterDate(shift_months(target, -9).isoformat(),
                            (shift_months(target, 9) + timedelta(days=1)).isoformat())
                .map(lambda image: prepare(image, inputs)))

    scenes = collection("HLSL30", ["B2", "B3", "B4", "B5", "B6", "B7"]).merge(
        collection("HLSS30", ["B2", "B3", "B4", "B8A", "B11", "B12"])
    ).filter(ee.Filter.gte("_coverage", 0.99)).filter(ee.Filter.lte("_cloud", 0.20))
    metadata = scene_metadata(ee, scenes)
    candidates = [{"id": scene_id, "date": datetime.fromtimestamp(t / 1000, UTC).date().isoformat()}
                  for scene_id, t in zip(metadata["ids"], metadata["times"])]
    selected = select_hls_sequence(candidates, target)
    images, bands = [], []
    for index, candidate in enumerate(selected):
        names = [f"t{index + 1}_{band}" for band in HLS_BANDS]
        images.append(ee.Image(scenes.filter(ee.Filter.eq("_id", candidate["id"])).first())
                      .select(HLS_BANDS, names))
        bands.extend(names)
    image = ee.Image.cat(images).toFloat().unmask(NODATA, sameFootprint=False)
    metadata = {"ids": [item["id"] for item in selected],
                "dates": [item["date"] for item in selected], "bands": bands}
    return image, params, metadata


def download_tiff(url, path):
    """Write atomically so interrupted requests are never mistaken for cached tiles."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    try:
        with urllib.request.urlopen(url, timeout=300) as response:
            payload = response.read()
        if payload[:4] not in (b"II*\x00", b"MM\x00*"):
            raise ValueError("Download response was not a GeoTIFF")
        temporary.write_bytes(payload)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["coregistered", "fixed"], required=True)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--output-dir", type=Path,
                        help="Default: imagery_<mode>/ beside this script")
    parser.add_argument("--sources", nargs="+", choices=GRIDS, default=list(GRIDS))
    parser.add_argument("--project", default=os.environ.get("GEE_PROJECT"))
    parser.add_argument("--num-workers", type=int, default=1, help="Concurrent survey downloads (default: 1)")
    parser.add_argument("--limit", type=int, help="Process only the first N eligible surveys")
    parser.add_argument("--dry-run", action="store_true", help="Count requests without network access")
    args = parser.parse_args(argv)
    args.output_dir = args.output_dir or HERE / f"imagery_{args.mode}"
    if args.num_workers < 1:
        parser.error("--num-workers must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    rows, skipped = load_surveys(args.benchmark, args.mode)
    print(f"{len(rows):,} eligible surveys; skipped: {skipped}", flush=True)
    if args.limit:
        rows = rows[:args.limit]
    sources = list(dict.fromkeys(args.sources))
    manifest = args.output_dir / "manifest.csv"
    cached = {}
    if manifest.exists():
        with manifest.open(newline="") as handle:
            for record in csv.DictReader(handle):
                path = args.output_dir / record["path"]
                if record["status"] == "ok" and path.is_file() and path.stat().st_size:
                    cached[record["tile_key"]] = record
    requests = {tile_key(row, source) for row in rows for source in sources}
    print(f"{len(requests):,} unique patches; {len(requests & cached.keys()):,} cached; "
          f"at most {len(requests - cached.keys()):,} new downloads", flush=True)
    if args.dry_run or not rows:
        return 0
    ee = None
    if requests - cached.keys():
        if not args.project:
            parser.error("Set --project or GEE_PROJECT (or use --dry-run)")
        import ee
        ee.Initialize(project=args.project)
    transform = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Shared tiles are downloaded once, even when surveys run concurrently.
    tile_locks = {key: Lock() for key in requests}

    def download_survey(row):
        row["longitude"], row["latitude"] = transform.transform(row["x"], row["y"])
        records = []
        for source in sources:
            key = tile_key(row, source)
            path = Path("tiles") / source / f"{key}.tif"
            with tile_locks[key]:
                record = dict(cached.get(key, {}))
                record.update({"mode": args.mode, "SurveyID": row["SurveyID"],
                               "SurveyDate": row.get("SurveyDate", ""), "split": row.get("split", ""),
                               "target_date": row["target_date"].isoformat(), "source": source,
                               "tile_key": key, "path": path.as_posix(), "error": ""})
                if key not in cached:
                    try:
                        image, params, metadata = prepare_patch(ee, row, source)
                        download_tiff(image.getDownloadURL(params), args.output_dir / path)
                        dates = metadata.get("dates") or [
                            datetime.fromtimestamp(t / 1000, UTC).isoformat() for t in metadata["times"]
                        ]
                        record.update(status="ok", scene_ids=json.dumps(metadata["ids"]),
                                      acquisition_dates=json.dumps(dates), bands=json.dumps(metadata["bands"]))
                        cached[key] = dict(record)
                    except Exception as exc:
                        record.update(status="error", error=str(exc))
                        print(f"{row['SurveyID']} {source}: {exc}", flush=True)
            records.append(record)
        return records

    failures = 0
    with manifest.open("a", newline="") as handle, ThreadPoolExecutor(max_workers=args.num_workers) as executor:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        if handle.tell() == 0:
            writer.writeheader()
        # Only this thread writes the manifest; preserve benchmark row order.
        remaining = iter(rows)
        pending = deque(executor.submit(download_survey, row)
                        for row in islice(remaining, args.num_workers))
        index = 0
        while pending:
            records = pending.popleft().result()
            index += 1
            for record in records:
                failures += record["status"] == "error"
                writer.writerow(record)
                handle.flush()
            print(f"{index}/{len(rows)} {records[0]['SurveyID']}", flush=True)
            row = next(remaining, None)
            if row is not None:
                pending.append(executor.submit(download_survey, row))
    print(f"Finished; {failures} failed requests (details in {manifest})")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
