# Prepare expert raster features

Run commands from `vegbench/` after the [project setup](../README.md).

## Steps

1. Ensure `gdalbuildvrt` is on `PATH`. Copernicus downloads also need the `aws`
   CLI; AWS credentials are not required.

2. Download the elevation and soil rasters:

   ```bash
   uv run reproducibility/b_generate_inputs/ii_generate_embeddings/Baselines/download_copernicus_glo30.py
   uv run reproducibility/b_generate_inputs/ii_generate_embeddings/Baselines/download_polaris.py
   ```

   Files are saved in this directory under `copernicus_glo30/` and `polaris/`.
   Add `--dry-run` to preview downloads.

3. Download the [WERK statewide 30 m TIFFs](https://scil-data.sdsc.edu/data/nasa-werk/statewide-30m/)
   into `reproducibility/expert_features/werk_lidar/`.

4. Generate baseline features:

   ```bash
   uv run reproducibility/b_generate_inputs/ii_generate_embeddings/launch.py --mode fixed --models Baselines
   uv run reproducibility/b_generate_inputs/ii_generate_embeddings/launch.py --mode coregistered --models Baselines
   ```

   Center-pixel features also need the downloaded imagery. Static raster and
   coordinate features are shared from `embeddings_fixed/Baselines/` in both
   modes. Add `--submitit` to submit jobs using `.env` resources.

5. Continue with [other embeddings](../b_generate_inputs/ii_generate_embeddings/README.md)
   or [prediction](../c_run_prediction/README.md) once the required features are ready.

## Extraction options

Raster extraction uses four CPU workers by default and reports completed layers.
Set `--num-workers` when running the extractor directly, for example:

```bash
uv run reproducibility/b_generate_inputs/ii_generate_embeddings/Baselines/extract_features.py --data-variant fixed --feature-set polaris --num-workers 8
```

Use `--num-workers 1` for sequential extraction.
