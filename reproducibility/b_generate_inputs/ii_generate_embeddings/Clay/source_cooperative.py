"""Source Cooperative discovery, caching, and spatial matching for Clay."""

from __future__ import annotations

import math
import re
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import fiona
import numpy as np
import pyarrow.parquet as pq
import requests
from pyproj import CRS, Transformer
from shapely import Point, STRtree, from_wkb
from shapely.geometry import shape

SOURCE_DATA_ROOT = "https://data.source.coop"
SOURCE_S3_LIST_URL = (
    "https://s3.us-west-2.amazonaws.com/us-west-2.opendata.source.coop/"
)
NAIP_PREFIX = "clay/clay-v1-5-naip-2"
LGND_PREFIX_TEMPLATE = (
    "clay/lgnd-embeddings/monthly-aggregated/model_version=v1.5/"
    "collection=sentinel-2-l2a/chip_size={chip_size}/dims={dimensions}"
)
GEOHASH_BASE32 = "0123456789bcdefghjkmnpqrstuvwxyz"
S3_XML_NAMESPACE = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
MONTH_PATTERN = re.compile(r"/year=(\d{4})/month=(\d{2})/")


@dataclass(frozen=True)
class SentinelProduct:
    name: str
    chip_size: str
    dimensions: int

    @property
    def prefix(self) -> str:
        return LGND_PREFIX_TEMPLATE.format(
            chip_size=self.chip_size,
            dimensions=self.dimensions,
        )


SENTINEL_PRODUCTS = {
    "monthly-1280m-256d": SentinelProduct(
        name="monthly-1280m-256d", chip_size="1280m", dimensions=256
    ),
    "monthly-2560m-1024d": SentinelProduct(
        name="monthly-2560m-1024d", chip_size="2560m", dimensions=1024
    ),
}
DEFAULT_SENTINEL_PRODUCT = "monthly-1280m-256d"


@dataclass(frozen=True)
class NaipTile:
    filename: str
    apfo: str
    distance: float


@dataclass(frozen=True)
class PointRequest:
    row_index: int
    longitude: float
    latitude: float
    request_metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class EmbeddingMatch:
    embedding: np.ndarray
    geometry_wkb: bytes
    distance: float
    tie_breaker: str
    metadata: dict[str, Any]


def source_url(key: str) -> str:
    return f"{SOURCE_DATA_ROOT}/{key.lstrip('/')}"


def list_s3_keys(
    prefix: str,
    *,
    session: Any = requests,
    max_keys: int = 1000,
) -> list[str]:
    """List every public Source Cooperative S3 key below ``prefix``."""
    keys: list[str] = []
    continuation: str | None = None
    while True:
        params: dict[str, Any] = {
            "list-type": "2",
            "prefix": prefix.lstrip("/"),
            "max-keys": int(max_keys),
        }
        if continuation is not None:
            params["continuation-token"] = continuation
        response = session.get(SOURCE_S3_LIST_URL, params=params, timeout=120)
        response.raise_for_status()
        root = ET.fromstring(response.content)
        keys.extend(
            node.text
            for node in root.findall("s3:Contents/s3:Key", S3_XML_NAMESPACE)
            if node.text
        )
        truncated = root.findtext(
            "s3:IsTruncated", default="false", namespaces=S3_XML_NAMESPACE
        )
        if truncated.lower() != "true":
            break
        continuation = root.findtext(
            "s3:NextContinuationToken", namespaces=S3_XML_NAMESPACE
        )
        if continuation is None:
            raise RuntimeError(
                "Truncated Source Cooperative listing has no continuation token"
            )
    return keys


def available_sentinel_months(
    geohash: str,
    product: SentinelProduct,
    *,
    session: Any = requests,
) -> list[tuple[int, int]]:
    prefix = f"{product.prefix}/geohash={geohash}/"
    months = {
        (int(match.group(1)), int(match.group(2)))
        for key in list_s3_keys(prefix, session=session)
        if (match := MONTH_PATTERN.search(key)) is not None
    }
    return sorted(months)




def ordered_available_months(
    requested_year: int,
    requested_month: int,
    available: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Order hosted months for spatial retries without looking at labels.

    Requests before coverage advance from the earliest hosted month. Requests
    within coverage try the smallest temporal distance first, preferring the
    earlier month on a tie.
    """
    values = sorted({(int(year), int(month)) for year, month in available})
    if not values:
        return []
    requested = (int(requested_year), int(requested_month))
    if requested < values[0]:
        return values
    requested_ordinal = requested[0] * 12 + requested[1] - 1
    return sorted(
        values,
        key=lambda value: (
            abs(value[0] * 12 + value[1] - 1 - requested_ordinal),
            value,
        ),
    )


def sentinel_partition_keys(
    geohash: str,
    year: int,
    month: int,
    product: SentinelProduct,
    *,
    session: Any = requests,
) -> list[str]:
    prefix = (
        f"{product.prefix}/geohash={geohash}/year={int(year)}/month={int(month):02d}/"
    )
    return [
        key for key in list_s3_keys(prefix, session=session) if key.endswith(".parquet")
    ]


def atomic_download(
    url: str,
    destination: Path,
    *,
    session: Any = requests,
) -> Path:
    destination = Path(destination)
    if destination.is_file() and destination.stat().st_size > 0:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        try:
            with session.get(url, stream=True, timeout=120) as response:
                response.raise_for_status()
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(destination)
    return destination


def cached_key_path(cache_root: Path, key: str) -> Path:
    return Path(cache_root) / Path(key)


def geohash_encode(latitude: float, longitude: float, precision: int = 2) -> str:
    latitude_interval = [-90.0, 90.0]
    longitude_interval = [-180.0, 180.0]
    output: list[str] = []
    bits = [16, 8, 4, 2, 1]
    bit = character = 0
    longitude_turn = True
    while len(output) < precision:
        interval = longitude_interval if longitude_turn else latitude_interval
        value = longitude if longitude_turn else latitude
        midpoint = (interval[0] + interval[1]) / 2
        if value >= midpoint:
            character |= bits[bit]
            interval[0] = midpoint
        else:
            interval[1] = midpoint
        longitude_turn = not longitude_turn
        if bit < 4:
            bit += 1
        else:
            output.append(GEOHASH_BASE32[character])
            bit = character = 0
    return "".join(output)


def geohash_prefixes_for_point(
    latitude: float,
    longitude: float,
    *,
    precision: int = 2,
    buffer_m: float = 2500.0,
) -> tuple[str, ...]:
    """Return point and neighboring prefixes that may own its chip centroid."""
    latitude_delta = float(buffer_m) / 111_320.0
    longitude_scale = max(math.cos(math.radians(float(latitude))), 1e-6)
    longitude_delta = float(buffer_m) / (111_320.0 * longitude_scale)
    prefixes = {
        geohash_encode(
            float(latitude) + y_offset * latitude_delta,
            float(longitude) + x_offset * longitude_delta,
            precision,
        )
        for y_offset in (-1, 0, 1)
        for x_offset in (-1, 0, 1)
    }
    return tuple(sorted(prefixes))


def naip_resolution(year: int) -> str:
    if int(year) in {2012, 2014}:
        return "100cm"
    return "60cm"


def naip_parquet_key(
    state: str, year: int, filename: str, apfo: str | None = None
) -> str:
    stem = Path(filename).stem
    stem_parts = stem.split("_")
    if (
        int(year) != 2018
        and len(stem_parts) >= 2
        and len(stem_parts[-1]) == 8
        and stem_parts[-1].isdigit()
        and len(stem_parts[-2]) == 8
        and stem_parts[-2].isdigit()
    ):
        # The older/2020 footprint indexes append a verification date, while
        # NAIP on AWS and the hosted Clay Parquets use only the acquisition date.
        stem = "_".join(stem_parts[:-1])
    if apfo is None or not str(apfo).strip():
        parts = stem.split("_")
        if len(parts) < 2 or len(parts[1]) < 5:
            raise ValueError(
                f"Cannot derive APFO directory from NAIP filename: {filename}"
            )
        apfo = parts[1][:5]
    else:
        apfo = str(apfo)[:5]
    return (
        f"{NAIP_PREFIX}/{state.lower()}/{int(year)}/{naip_resolution(year)}/"
        f"rgbir_cog/{apfo}/{stem}.parquet"
    )


def _footprint_shapefile(root: Path, state: str, year: int) -> Path:
    directory = Path(root) / f"{state.lower()}_shpfl_{int(year)}"
    candidates = sorted(directory.glob("*.shp"))
    if not candidates:
        raise FileNotFoundError(f"No NAIP footprint shapefile found in {directory}")

    scored: list[tuple[int, Path]] = []
    for candidate in candidates:
        with fiona.open(candidate) as source:
            names = {name.lower() for name in source.schema["properties"]}
        score = (
            2
            if "filename" in names and "apfoname" in names
            else 1
            if "filename" in names
            else 0
        )
        scored.append((score, candidate))
    score, selected = max(scored, key=lambda item: (item[0], item[1].name))
    if score == 0:
        raise ValueError(f"NAIP footprint files in {directory} have no filename field")
    return selected


def naip_tile_candidates(
    rows: Iterable[tuple[int, float, float]],
    *,
    footprints_root: Path,
    state: str,
    year: int,
) -> dict[int, list[NaipTile]]:
    """Spatially join WGS84 points to a year-specific NAIP tile index."""
    shapefile = _footprint_shapefile(footprints_root, state, year)
    polygons = []
    properties: list[dict[str, Any]] = []
    with fiona.open(shapefile) as source:
        source_crs = CRS.from_user_input(source.crs_wkt or source.crs)
        for feature in source:
            if feature["geometry"] is None:
                continue
            polygons.append(shape(feature["geometry"]))
            properties.append(dict(feature["properties"]))
    tree = STRtree(polygons)
    transformer = Transformer.from_crs("EPSG:4326", source_crs, always_xy=True)

    output: dict[int, list[NaipTile]] = {}
    for row_index, longitude, latitude in rows:
        x, y = transformer.transform(float(longitude), float(latitude))
        point = Point(x, y)
        candidates = []
        for polygon_index in tree.query(point):
            polygon_index = int(polygon_index)
            polygon = polygons[polygon_index]
            if not polygon.covers(point):
                continue
            values = properties[polygon_index]
            by_lower = {str(key).lower(): value for key, value in values.items()}
            filename = str(by_lower["filename"])
            apfo = str(by_lower.get("apfoname") or Path(filename).stem.split("_")[1])
            candidates.append(
                NaipTile(
                    filename=filename,
                    apfo=apfo[:5],
                    distance=float(polygon.centroid.distance(point)),
                )
            )
        output[int(row_index)] = sorted(
            candidates, key=lambda tile: (tile.distance, tile.filename)
        )
    return output


def _decoded_schema_metadata(parquet: pq.ParquetFile) -> dict[str, str]:
    return {
        key.decode("utf-8", errors="replace"): value.decode("utf-8", errors="replace")
        for key, value in (parquet.schema_arrow.metadata or {}).items()
    }


def match_embedding_parquets(
    requests_by_path: Mapping[Path, Sequence[PointRequest]],
    *,
    urls_by_path: Mapping[Path, str],
    embedding_column: str,
    dimensions: int,
    metadata_columns: Sequence[str] = (),
    batch_size: int = 8192,
) -> dict[int, EmbeddingMatch]:
    """Strictly match points to covering chip polygons from local Parquets."""
    matches: dict[int, EmbeddingMatch] = {}
    for path in sorted(requests_by_path, key=str):
        requests_for_path = {
            request.row_index: request for request in requests_by_path[path]
        }
        if not requests_for_path:
            continue
        request_values = list(requests_for_path.values())
        points = np.asarray(
            [Point(request.longitude, request.latitude) for request in request_values],
            dtype=object,
        )
        point_tree = STRtree(points)
        parquet = pq.ParquetFile(path)
        file_metadata = _decoded_schema_metadata(parquet)
        columns = ["geometry", embedding_column, *metadata_columns]
        source = urls_by_path[path]
        row_offset = 0
        for batch in parquet.iter_batches(batch_size=batch_size, columns=columns):
            values = batch.to_pydict()
            geometries_raw = values["geometry"]
            valid_positions = [
                position
                for position, geometry in enumerate(geometries_raw)
                if geometry is not None
            ]
            if not valid_positions:
                row_offset += len(geometries_raw)
                continue
            polygons = from_wkb(
                [geometries_raw[position] for position in valid_positions]
            )
            pairs = point_tree.query(polygons, predicate="covers")
            for polygon_position, point_position in zip(pairs[0], pairs[1]):
                batch_position = valid_positions[int(polygon_position)]
                request = request_values[int(point_position)]
                embedding = np.asarray(
                    values[embedding_column][batch_position], dtype=np.float32
                )
                if embedding.shape != (int(dimensions),):
                    raise ValueError(
                        f"{path} row {row_offset + batch_position} has embedding "
                        f"shape {embedding.shape}; expected {(int(dimensions),)}"
                    )
                polygon = polygons[int(polygon_position)]
                distance = float(polygon.centroid.distance(points[int(point_position)]))
                tie_breaker = f"{source}:{row_offset + batch_position:012d}"
                previous = matches.get(request.row_index)
                if previous is not None and (
                    previous.distance,
                    previous.tie_breaker,
                ) <= (
                    distance,
                    tie_breaker,
                ):
                    continue
                row_metadata = {
                    column: values[column][batch_position]
                    for column in metadata_columns
                }
                matches[request.row_index] = EmbeddingMatch(
                    embedding=embedding,
                    geometry_wkb=bytes(geometries_raw[batch_position]),
                    distance=distance,
                    tie_breaker=tie_breaker,
                    metadata={
                        **dict(request.request_metadata),
                        **row_metadata,
                        "source_url": source,
                        "file_metadata": file_metadata,
                    },
                )
            row_offset += len(geometries_raw)
    return matches
