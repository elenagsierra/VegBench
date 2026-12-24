# Download imagery

Run commands from `vegbench/` after the [project setup](../../README.md). You can skip this step by downloading imagery from [HuggingFace](https://huggingface.co/datasets/elenagsierra/VegBench)

## Steps

1. Preview eligible surveys without authentication or downloads:

   ```bash
   uv run reproducibility/b_generate_inputs/i_download_imagery/download_imagery.py --mode fixed --dry-run
   uv run reproducibility/b_generate_inputs/i_download_imagery/download_imagery.py --mode coregistered --dry-run
   ```

   `fixed` targets June 15, 2018 for all benchmark surveys. `coregistered` uses
   survey dates for the 2017+ cohort.

2. Authenticate with Earth Engine if you have not already:

   ```bash
   uv run earthengine authenticate
   ```

3. Download both modes using your enabled Earth Engine project:

   ```bash
   uv run reproducibility/b_generate_inputs/i_download_imagery/download_imagery.py \
     --mode fixed --project YOUR-GEE-PROJECT
   uv run reproducibility/b_generate_inputs/i_download_imagery/download_imagery.py \
     --mode coregistered --project YOUR-GEE-PROJECT
   ```

   Add `--limit 1` for a small first download. Successful downloads recorded in
   `manifest.csv` are reused when you repeat a command. Run one downloader per
   output directory.

4. After downloads finish, create the compact indices:

   ```bash
   uv run reproducibility/b_generate_inputs/i_download_imagery/summarize_manifest.py --mode fixed
   uv run reproducibility/b_generate_inputs/i_download_imagery/summarize_manifest.py --mode coregistered
   ```

   Each writes `manifest_summary.csv` beside its mode's `manifest.csv`.
   Rerun it after additional downloads.

5. Continue with [embedding generation](../ii_generate_embeddings/README.md).

## Contents

| File or directory | Purpose |
| --- | --- |
| `download_imagery.py` | Downloads NAIP, Sentinel, Landsat, and HLS tiles through Earth Engine. |
| `summarize_manifest.py` | Builds the compact survey/source index. |
| `imagery_fixed/`, `imagery_coregistered/` | Generated output directories, each containing `tiles/`, `manifest.csv`, and the summary. |

## Output details and options

Landsat downloads are single nearest-date Landsat 8/9 Collection 2 Level 2
scenes: June 15, 2018 for fixed, or the survey date for coregistered. Each
224×224 tile uses 30 m pixels and six surface-reflectance bands. Clouds,
shadows, snow, fill, and saturated pixels are masked to -9999 after selecting
the nearest scene; scenes are not composited. Acquisition dates and scene IDs
are recorded in manifest.csv.

Add `--num-workers 4` to download four surveys concurrently. The default is 1.

Downloads default to `imagery_fixed/` for `--mode fixed` and
`imagery_coregistered/` for `--mode coregistered`, beside these scripts.
Each directory contains its own `manifest.csv` and `tiles/`. Use `--output-dir`
to override the download directory. Existing files are not moved automatically;
point to the existing directory to resume its downloads.

The summarizer reads each mode's `manifest.csv` and writes `manifest_summary.csv`
beside it, leaving `manifest.csv` untouched. Specify `--mode` unless passing an explicit
`--manifest`. The mode selects the default directory; it does not filter rows
in an explicitly supplied manifest.
It keeps one row per `(mode, SurveyID, source)`, preferring the last successful
entry with an existing, nonempty file; otherwise it keeps the last entry.
CSV order determines recency. Shared tiles retain a row for each survey.
The index covers the whole manifest history, not just the current benchmark.
Use `ready_for_embedding == "True"` to select usable rows. File checks do not
validate TIFF contents; downstream readers must mask `-9999` nodata pixels.
The added columns are `file_exists`, `file_nonempty`, `ready_for_embedding`, and
`manifest_entries` (the number of original entries for that survey/source).
All original columns are preserved, and tile paths remain relative to the
imagery directory. File availability is a snapshot; rerun after more downloads.
File checks are cached per path to avoid repeated filesystem lookups.

Override paths with `--manifest PATH`, `--output PATH`, and `--imagery-dir PATH`.
By default tile paths are resolved against the input manifest's directory and
the summary is written beside it. Run after downloads finish to avoid reading
an incomplete final row.
