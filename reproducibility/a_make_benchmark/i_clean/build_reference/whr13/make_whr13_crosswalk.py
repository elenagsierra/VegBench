"""Create a crosswalk between CWHR and WHR13
    output is a CSV with columns:
        cwhr_code, cwhr_name, whr13_code, whr13_name

Source: the value attribute table (VAT_fveg22_1) inside fveg22_1.gdb, the
FVEG22_1 vegetation raster. Each of its ~42,000 rows is a raster value that
already carries both its CWHR type and the matching WHR13 class, so the
crosswalk is the distinct combinations (62 CWHR types -> 13 WHR13 classes).

    cd baseline && uv run build_reference/whr13/make_whr13_crosswalk.py [--output whr13_crosswalk.csv]
"""
import argparse
import csv
from pathlib import Path

from pyogrio.raw import read

HERE = Path(__file__).parent
VAT_TABLE = HERE / 'fveg22_1.gdb' / 'a0000000e.gdbtable'
# Table column -> output column
COLUMNS = {'WHRTYPE': 'cwhr_code', 'WHRNAME': 'cwhr_name', 'WHR13NUM': 'whr13_code', 'WHR13NAME': 'whr13_name'}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, default=HERE / 'whr13_crosswalk.csv')
    args = p.parse_args()

    meta, _, _, data = read(VAT_TABLE, columns=list(COLUMNS))
    by_name = dict(zip(meta['fields'], data))
    # Distinct (cwhr, whr13) combinations, sorted by CWHR code.
    rows = sorted({tuple(str(v) for v in row) for row in zip(*(by_name[c] for c in COLUMNS))})

    # Each CWHR type must map to exactly one WHR13 class.
    cwhr_codes = [r[0] for r in rows]
    assert len(cwhr_codes) == len(set(cwhr_codes)), 'a CWHR code maps to more than one WHR13 class'

    with args.output.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(COLUMNS.values())
        w.writerows(rows)
    print(f'Wrote {len(rows)} rows to {args.output}')

if __name__ == "__main__":
    main()