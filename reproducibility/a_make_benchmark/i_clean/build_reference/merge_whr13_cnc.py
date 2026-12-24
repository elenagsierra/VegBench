"""Add a WHR13 column to the CNPS associations CSV The WHR13 class(es) is determined by the CWHR type of the alliance.
Add an association_ca_code column from the nat_communities_list where available, we only consider exact alpha character matches to the association and alliance to add the association_ca_code.

    uv run merge_whr13_cnc.py --output reference.csv [--input cnps_associations.csv]

Adds columns whr13_code, whr13_name and association_ca_code. Problems are printed, not hidden:
  - a CWHR name with no WHR13 match (WHR13 left out for that name)
  - an alliance whose CWHR types map to different WHR13 classes (all are kept, joined with ", ")
  - an association with no natural-communities match (association_ca_code left blank)
"""
import argparse
import csv
from pathlib import Path

import openpyxl

HERE = Path(__file__).parent
CROSSWALK = HERE / 'whr13' / 'whr13_crosswalk.csv'
NAT_COMMUNITIES = HERE / 'nat_communities_list' / '2_CaliforniaNaturalCommunities_20260612.xlsx'


def alpha(s):
    """Letters only, lowercased: 'Alpine dwarf-shrub' and 'Alpine-Dwarf Shrub' both become 'alpinedwarfshrub'."""
    # Excel stores a carriage return inside a cell as the text '_x000D_'; drop it so its letters don't count.
    return ''.join(c for c in (s or '').replace('_x000D_', '').replace(' and ', '') if c.isalpha()).lower()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, default=HERE / 'cnps_associations.csv')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()

    # CWHR name -> (WHR13 code, WHR13 name)
    whr13 = {alpha(r['cwhr_name']): (r['whr13_code'], r['whr13_name']) for r in csv.DictReader(CROSSWALK.open(encoding='utf-8'))}

    # (alliance, association) -> association CA code, from the Active sheet
    sheet = openpyxl.load_workbook(NAT_COMMUNITIES, read_only=True)['qNClist_ActiveAll']
    rows_iter = sheet.iter_rows(values_only=True)
    header = {name: i for i, name in enumerate(next(rows_iter))}
    ca_codes = {}
    for t in rows_iter:
        key = (alpha(t[header['7_Alliance_ScientificName']]), alpha(t[header['8_Association_ScientificName']]))
        code = t[header['AssociationCaCode']]
        if ca_codes.setdefault(key, code) != code:
            raise SystemExit(f'Conflicting association CA codes for {key}: {ca_codes[key]} vs {code}')

    rows = list(csv.DictReader(args.input.open(encoding='utf-8')))
    reported = set()  # report each alliance's WHR13 problem once, not once per association row
    for r in rows:
        # WHR13: one class per CWHR type in the alliance's comma-separated whr cell.
        found = {}
        for name in filter(None, r['whr'].split(', ')):
            if alpha(name) in whr13:
                found[whr13[alpha(name)][0]] = whr13[alpha(name)][1]
        reported.add(r['cnps_alliance_id'])
        r['whr13_code'] = ', '.join(found)
        r['whr13_name'] = ', '.join(found.values())

        # Association CA code: exact match on the letters of alliance and association.
        r['association_ca_code'] = ''
        if r['association']:
            code = ca_codes.get((alpha(r['alliance']), alpha(r['association'])))
            if code:
                r['association_ca_code'] = code
            else:
                print(f"NO CA CODE: {r['alliance']} | {r['association']}")

    with args.output.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'Wrote {len(rows)} rows to {args.output}')

if __name__ == "__main__":
    main()