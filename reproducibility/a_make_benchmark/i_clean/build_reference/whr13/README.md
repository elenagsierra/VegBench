# CWHR-to-WHR13 crosswalk

Use the supplied `whr13_crosswalk.csv` when building the vegetation reference.
It maps CWHR habitat types to the 13 WHR13 classes using CAL FIRE's
Vegetation by Wildlife Habitat Relationships 2022 data (`fveg22_1.gdb`).

## Steps to rebuild

1. Obtain `fveg22_1.gdb` from the
   [CAL FIRE GIS data page](https://www.fire.ca.gov/Home/What-We-Do/Fire-Resource-Assessment-Program/GIS-Mapping-and-Data-Analytics).
   Place the extracted geodatabase in this `whr13/` directory.
2. From `vegbench/`, run:

   ```bash
   cd reproducibility/a_make_benchmark/i_clean/build_reference/whr13
   uv run make_whr13_crosswalk.py
   ```

   The script reads the raster's value attribute table and overwrites
   `whr13_crosswalk.csv` with distinct CWHR-to-WHR13 mappings.
3. Continue with the reference merge in the [cleaning steps](../../README.md).

## Contents

| File | Purpose or source |
| --- | --- |
| `README.md` | These source and rebuilding instructions. |
| `make_whr13_crosswalk.py` | Extracts the crosswalk from `fveg22_1.gdb/a0000000e.gdbtable`. |
| `whr13_crosswalk.csv` | Supplied extraction output: `cwhr_code`, `cwhr_name`, `whr13_code`, and `whr13_name`. |
| `fveg22_1.gdb/` | External CAL FIRE data, required only when rebuilding the crosswalk. |
