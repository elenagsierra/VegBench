"""Convert the ds1020 survey points layer to CSV (one row per survey, with x/y in EPSG:3310)."""

import csv
import struct
import sys

from pyogrio.raw import read

gdb, out = "ds1020.gdb", sys.argv[1] if len(sys.argv) > 1 else "ds1020.csv"
meta, _, geoms, data = read(gdb, layer="ds1020")

with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(list(meta["fields"]) + ["x", "y"])
    for i, wkb in enumerate(geoms):
        x, y = struct.unpack("<2d", wkb[5:21]) if wkb else ("", "")  # little-endian 2D point WKB
        w.writerow(["" if d[i] is None or d[i] != d[i] else d[i] for d in data] + [x, y])
