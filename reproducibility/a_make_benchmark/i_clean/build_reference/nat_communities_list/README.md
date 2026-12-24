# California Natural Communities list

This spreadsheet supplies association CA codes for the vegetation reference.
Association names and the vegetation hierarchy come from MCV Online; this list
only supplements their codes.

## Steps

1. Use the supplied `2_CaliforniaNaturalCommunities_20260612.xlsx`, the
   June 12, 2026 version from the
   [CDFW Natural Communities lists](https://wildlife.ca.gov/Data/VegCAMP/Natural-Communities#lists).
2. Keep the spreadsheet in this directory. `../merge_whr13_cnc.py` reads its
   `qNClist_ActiveAll` sheet and matches alliance and association names to add
   `association_ca_code` to `reference.csv`.
3. Run the merge as described in the [cleaning steps](../../README.md).

## Contents

| File | Purpose or source |
| --- | --- |
| `README.md` | These source and version notes. |
| `2_CaliforniaNaturalCommunities_20260612.xlsx` | Supplied CDFW spreadsheet consumed by the reference merge. |
