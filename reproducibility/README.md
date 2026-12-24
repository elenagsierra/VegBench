# Reproduce the paper results

Commands should be run from `vegbench/` unless a step says otherwise.
Follow steps **a → b → c → d**. Use the supplied
   [benchmark.csv](a_make_benchmark/ii_split/benchmark.csv) to start at step b.

## Steps

1. Use Python 3.12 and `uv`. Initialize SatCLIP and install the project environment:

   ```bash
   git submodule update --init reproducibility/model_weights/satclip
   uv sync --locked
   ```

   The root `pyproject.toml` includes the reproduction dependencies by default.
   Use this environment as the kernel for the preparation notebooks.

2. Choose the benchmark. Use the supplied
   [benchmark.csv](a_make_benchmark/ii_split/benchmark.csv) to preserve its labels
   and split assignments.
   To rebuild the benchmark, follow the [cleaning steps](a_make_benchmark/i_clean/README.md),
   then the [splitting steps](a_make_benchmark/ii_split/README.md).

3. Authenticate for Earth Engine downloads if you are downloading imagery or AlphaEarth embeddings:

   ```bash
   uv run earthengine authenticate
   ```

   Use an enabled Earth Engine project. Replace `YOUR-GEE-PROJECT` in the stage
   commands with its project ID.

4. Follow the [imagery download steps](b_generate_inputs/i_download_imagery/README.md)
   for both date settings. `fixed` targets June 15, 2018; `coregistered` uses
   survey dates for the 2017+ cohort. Outputs go to
   `b_generate_inputs/i_download_imagery/imagery_<mode>/`.
   **Alternatively, use the imagery provided on [HuggingFace](https://huggingface.co/datasets/elenagsierra/VegBench).**

5. Prepare the [model weights](model_weights/README.md),
   [expert raster inputs](expert_features/README.md), and
   [BioClim rasters](rasters/README.md) required by your selected models.
   Follow the [embedding steps](b_generate_inputs/ii_generate_embeddings/README.md).
   Outputs go to `b_generate_inputs/ii_generate_embeddings/embeddings_<mode>/`.

6. Follow the [prediction steps](c_run_prediction/README.md) to preview the
   experiment grid, check inputs, and train locally or submit cluster jobs.
   Results go to `c_run_prediction/results/<regime>/`.

7. Follow the [analysis steps](d_analyze_results/README.md) to compute prediction
   and expert-map metrics. Outputs go to `d_analyze_results/metrics/` and
   `d_analyze_results/map_metrics/`.

## Contents

| Directory | Purpose |
| --- | --- |
| `a_make_benchmark/i_clean/` | Vegetation reference, survey cleaning, and map labels. |
| `a_make_benchmark/ii_split/` | Spatial splits and supplied benchmark CSVs. |
| `b_generate_inputs/i_download_imagery/` | Imagery downloader and manifests. |
| `b_generate_inputs/ii_generate_embeddings/` | Model embeddings and baseline features. |
| `c_run_prediction/` | Probe training, image fine-tuning, and cross-input inference. |
| `d_analyze_results/` | Prediction and expert-map evaluation. |
| `model_weights/` | Pretrained model files and SatCLIP source. |
| `expert_features/` | Elevation, soil, and LiDAR raster inputs. |
| `rasters/` | BioClim rasters and California boundary. |
