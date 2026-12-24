# Prepare model weights

Prepares only the weights needed by your selected models. Run commands from
`vegbench/` after the [project setup](../README.md).

## Steps

1. Initialize the SatCLIP source if you will use SatCLIP:

   ```bash
   git submodule update --init reproducibility/model_weights/satclip
   ```

2. Place manually obtained weights in the matching folders under
   `reproducibility/model_weights/`: `DINOv3/`, `DINOv3_Sat/`, `CRISP/`, and
   `Deepbiosphere/`. Models loaded from Hugging Face download their weights
   automatically and reuse cached files.

3. To store weights elsewhere, set an absolute path in the root `.env`:

   ```dotenv
   MODEL_WEIGHT_DIR=/absolute/path/to/model_weights
   ```

   Omit this setting to use this directory. The SatCLIP source submodule stays
   at `reproducibility/model_weights/satclip/` independently of this setting.

4. Follow the [embedding steps](../b_generate_inputs/ii_generate_embeddings/README.md).
   Use `--models` to select models and `--submitit` for cluster jobs.
   `--project` is required when AlphaEarth is selected.
