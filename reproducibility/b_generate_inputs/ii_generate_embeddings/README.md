# Generate embeddings and baseline features

Run commands from `vegbench/` after the [project setup](../../README.md).

## Steps

1. Finish the [imagery downloads](../i_download_imagery/README.md) for the modes
   you will use. Each imagery directory must contain `manifest.csv` and its tiles.

2. Prepare the [model weights](../../model_weights/README.md),
   [expert rasters](../../expert_features/README.md), and
   [BioClim rasters](../../rasters/README.md) needed by your selected models.
   MOSAIKS also needs the NAIP archive described below.

3. Preview the selected models and commands:

   ```bash
   uv run reproducibility/b_generate_inputs/ii_generate_embeddings/launch.py \
     --mode fixed --project YOUR-GEE-PROJECT --dry-run
   ```

   The default selects all models. Add `--models DINOv3 MOSAIKS` for a subset.

4. Generate fixed embeddings first, then coregistered embeddings:

   ```bash
   uv run reproducibility/b_generate_inputs/ii_generate_embeddings/launch.py \
     --mode fixed --project YOUR-GEE-PROJECT
   uv run reproducibility/b_generate_inputs/ii_generate_embeddings/launch.py \
     --mode coregistered --project YOUR-GEE-PROJECT
   ```

   Outputs go to `embeddings_fixed/` and `embeddings_coregistered/` beside the
   scripts. Existing outputs are reused. The order lets MOSAIKS reuse the fixed
   filter bank for both modes.

5. To submit cluster jobs, add `--submitit` to the same commands and configure
   resources in `.env`. Add `--dry-run` to preview jobs before submitting.

6. Continue with [prediction experiments](../../c_run_prediction/README.md).

## Options and model-specific requirements

Add `--dry-run` to preview commands and resources without submitting, or
`--models DINOv3 MOSAIKS` to select models. Omit `--submitit` to run sequentially
on your current machine. `SUBMITIT_DEBUG=1` runs Submitit jobs inline for debugging.
`--project` is required when AlphaEarth is selected (including the default model
list). Other models do not need it; Earth Engine project environment variables
are not used by the embedding launcher.

`--mode fixed` reads imagery from `i_download_imagery/imagery_fixed/`, and
`--mode coregistered` reads from `i_download_imagery/imagery_coregistered/`.
Each directory must contain `manifest.csv` and its referenced tiles.
Override this with `VEGBENCH_IMAGERY_DIR` (in the shell or `.env`) or
`--imagery-dir`; the explicit CLI flag takes precedence. The selected directory
is passed to all generators for both local and Submitit runs. These defaults
apply to this launcher; standalone generators still accept their own tile paths.

All embedding generators reuse existing outputs or cached rows by default
within the selected mode and output directory. Add `--overwrite` to regenerate
them. AlphaEarth reuses successful saved embeddings and downloads only
missing or failed rows. This also resumes interrupted runs automatically.

`.env` controls `SUBMITIT_SLURM_ACCOUNT`, `SUBMITIT_SLURM_PARTITION`,
`SUBMITIT_SLURM_QOS`, `SUBMITIT_TIMEOUT_MIN`, `SUBMITIT_SLURM_MEM`,
`SUBMITIT_CPUS_PER_TASK`, `SUBMITIT_SLURM_GPUS`, and `SUBMITIT_SLURM_REQUEUE`.
Hosted products and baselines request no GPU. Logs go under
`embeddings_<mode>/submitit/<model>/`; the launcher prints each job ID.

MOSAIKS fixed runs build their filter bank before extraction, reusing it when
present. Coregistered runs reuse that same `embeddings_fixed/MOSAIKS/filter_banks/`
checkpoint and extract features from coregistered imagery. They do not build or
overwrite a filter bank, even with `--overwrite`. Generate the fixed bank first;
the fixed and coregistered embedding tables then share one feature definition.
Standalone extraction also defaults to the fixed bank for coregistered inputs;
`--filter-bank` remains available as an explicit override. Existing tables from
another bank require `--overwrite` instead of being silently reused.
Set `NAIP_TIFF_SHPFILES` in `.env`: the index is resolved from
`ca_shpfl_2018/*.shp`, and TIFFs from the sibling `2018/ca_060cm_2018/` archive.
`NAIP_2018_ROOT` and `NAIP_2018_INDEX` override those defaults.

To reproduce the California 2018 TIFF archive, use the bundled downloader
(Bash and GNU `wget` required). From the repository root:

```bash
bash reproducibility/b_generate_inputs/ii_generate_embeddings/MOSAIKS/download_naip_2018.sh \
  --output-dir /path/to/naip/2018 --dry-run
bash reproducibility/b_generate_inputs/ii_generate_embeddings/MOSAIKS/download_naip_2018.sh \
  --output-dir /path/to/naip/2018
```

The four command lists in `MOSAIKS/wget_files/2018/files_{0,1,2,3}.txt`
pin 11,077 unique California NAIP 2018 TIFF URLs in the Azure NAIP v002
archive. The script reads the lists as data and preserves the URL's
`ca_060cm_2018/<quadrangle>/<filename>.tif` layout under `--output-dir`.
The dry run prints URL/destination pairs without creating files. Add `--part 0`
(or `1`, `2`, `3`) to process just one list; parallel jobs must use distinct parts.
Reruns skip nonempty final TIFFs and resume interrupted `.part` downloads,
renaming them only after `wget` succeeds. Existing TIFFs are assumed complete.

For this example, set `NAIP_2018_ROOT=/path/to/naip/2018/ca_060cm_2018` in `.env`.
The downloader fetches TIFFs only: also provide the California 2018 footprint
shapefile with its sidecar files through `NAIP_TIFF_SHPFILES` or `NAIP_2018_INDEX`
as described above. On the shared filesystem, the existing archive can instead
be used with `NAIP_TIFF_SHPFILES=/data/vision/beery/cachange/naip/tiff_shpfiles`.

To migrate existing coregistered MOSAIKS runs, first regenerate their features:

```bash
uv run reproducibility/b_generate_inputs/ii_generate_embeddings/launch.py \
  --mode coregistered --models MOSAIKS --overwrite --submitit
```

After that embedding job completes, retrain the coregistered experiments:

```bash
uv run reproducibility/c_run_prediction/launch.py \
  --stages temporal-probes --regimes coregistered_s2 \
  --embedding-models mosaiks --sources naip --rerun-completed --submitit
```

After training completes, refresh their opposite-input inference:

```bash
uv run reproducibility/c_run_prediction/cross_input.py \
  --models mosaiks --regimes coregistered_s2 --rerun-completed --submitit
```

All scripts use the root project environment and dependencies in `pyproject.toml`.
Run them with `uv run path/to/script.py`; no dependency groups or separate environments are needed.
Model weights default to `reproducibility/model_weights/`; set an absolute
`MODEL_WEIGHT_DIR` in `.env` to override this. Expert raster inputs default to
`reproducibility/expert_features/`; the baseline scripts accept
`--expert-features-root` to override this.
Expert raster baselines and latitude/longitude always use the full survey cohort
and write to `embeddings_fixed/Baselines/`, including coregistered launches.
Prediction selects the relevant survey cohort from these shared static tables.
SatCLIP uses the submodule at `reproducibility/model_weights/satclip`; initialize it with
`git submodule update --init reproducibility/model_weights/satclip` after cloning.
