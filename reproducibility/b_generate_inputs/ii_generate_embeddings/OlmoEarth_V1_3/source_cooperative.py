"""Read survey pixels from the public OlmoEarth v1.3 annual Zarr archive."""

from functools import lru_cache
import math

import numpy as np
from pyproj import Transformer

STORE_URL = "s3://olmoearth/olmoearth-v1-3-embeddings/embeddings.zarr"
ENDPOINT = "https://data.source.coop"
PRODUCT = "olmoearth-v1-3-embeddings"


def dequantize(values: np.ndarray) -> np.ndarray:
    """Invert signed square-root quantization, preserving nodata as NaN."""
    values = np.asarray(values)
    floats = np.where(values == -128, np.nan, values).astype(np.float32)
    return np.sign(floats) * np.square(np.abs(floats) / 127.5)


def pixel_location(longitude: float, latitude: float, attrs: dict) -> tuple[int, int]:
    transformer = Transformer.from_crs("EPSG:4326", attrs["proj:code"], always_xy=True)
    x, y = transformer.transform(longitude, latitude)
    a, b, c, d, e, f = attrs["spatial:transform"]
    if b != 0 or d != 0 or a <= 0 or e >= 0:
        raise ValueError("Expected a north-up OlmoEarth grid")
    # floor is essential just outside the top/left boundary: int would wrap it in.
    return math.floor((y - f) / e), math.floor((x - c) / a)


class AnnualEmbeddings:
    def __init__(self, dimensions: int = 128, *, root=None):
        if dimensions not in (64, 128):
            raise ValueError("Dimensions must be 64 or 128")
        if root is None:
            import zarr
            from obstore.store import S3Store

            zarr.config.set({"array.sharding_coalesce_max_gap_bytes": 0})
            s3 = S3Store.from_url(STORE_URL, endpoint=ENDPOINT, skip_signature=True)
            store = zarr.storage.ObjectStore(s3, read_only=True)
            root = zarr.open_group(store, mode="r")
        self.root = root
        self.dimensions = dimensions
        # Per-instance bounded cache: nearby surveys reuse decoded inner chunks.
        self._tile = lru_cache(maxsize=8)(self._read_tile)
        self._zone = lru_cache(maxsize=60)(self._open_zone)

    def _open_zone(self, name):
        zone = self.root[name]
        array = zone["embeddings"]
        if array.dtype != np.dtype("int8") or array.shape[1] != 128:
            raise ValueError("Expected 128-band int8 embeddings")
        years = np.asarray(zone["time"][:]).tolist()
        return zone, array, years

    def _read_tile(self, name, time_index, tile_row, tile_col):
        _, array, _ = self._zone(name)
        height, width = array.chunks[-2:]
        row, col = tile_row * height, tile_col * width
        return np.asarray(array[
            time_index, :self.dimensions,
            row:min(row + height, array.shape[2]),
            col:min(col + width, array.shape[3]),
        ])

    def sample(self, longitude: float, latitude: float, year: int):
        if not (math.isfinite(longitude) and math.isfinite(latitude)):
            raise ValueError("Coordinates must be finite")
        if not (-180 <= longitude <= 180 and -80 <= latitude <= 84):
            raise ValueError("Coordinate is outside the archive's UTM extent")
        number = min(60, int((longitude + 180) // 6) + 1)
        name = f"utm{number:02d}"
        zone, array, years = self._zone(name)
        if year not in years:
            raise ValueError(f"Year {year} unavailable; archive years: {years}")
        row, col = pixel_location(longitude, latitude, dict(zone.attrs))
        if not (0 <= row < array.shape[2] and 0 <= col < array.shape[3]):
            raise ValueError("Survey coordinate is outside zone bounds")
        height, width = array.chunks[-2:]
        tile = self._tile(name, years.index(year), row // height, col // width)
        vector = dequantize(tile[:, row % height, col % width])
        if vector.shape != (self.dimensions,) or not np.isfinite(vector).all():
            raise ValueError("Survey pixel is nodata in at least one band")
        return vector, {
            "olmoearth_utm_zone": name, "olmoearth_crs": zone.attrs["proj:code"],
            "olmoearth_pixel_row": row, "olmoearth_pixel_col": col,
        }
