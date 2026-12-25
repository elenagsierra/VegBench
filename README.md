![VegBench](./media/VegBenchHeaderDark.svg)
[Website](https://vegbench.csail.mit.edu) | [Paper](https://arxiv.org/abs/2612.40122)
# Run Inference
## Quick Start

Run from `vegbench/` using Python 3.12. Use the supplied
[benchmark](reproducibility/a_make_benchmark/ii_split/benchmark.csv) and preserve
its survey IDs and splits. Your model can use your choice of imagery, time series,
hosted representations, coordinates, or environmental features.

| What you provide | Command | What VegBench does |
| --- | --- | --- |
| Test predictions from your trained model | `vegbench evaluate` | Scores predictions against the benchmark. |
| Saved embeddings for train, validation, and test surveys | `vegbench embeddings` | Trains standard probes and evaluates their predictions. |

For test predictions, provide a CSV with `survey_point_id` and `predicted_label`
for every labeled test survey:

```bash
python3 -m pip install .
vegbench evaluate --benchmark reproducibility/a_make_benchmark/ii_split/benchmark.csv \
  --predictions predictions.csv --target alliance
```

For embeddings covering all benchmark surveys, provide an NPZ or Parquet file
with survey IDs and numeric features. This command consumes existing embeddings:

```bash
python3 -m pip install '.[embeddings]'
vegbench embeddings --benchmark reproducibility/a_make_benchmark/ii_split/benchmark.csv \
  --embeddings my_embeddings.npz
```

Defaults: all eight hierarchy levels (formation class through association),
linear probes, full training budget, seeds `0 1 2`, and `fixed_all_years`.
This produces 24 probe runs. Use `--targets alliance` for an alliance-only run.

## Optional model contributions

PRs can add model folders in
[`ii_generate_embeddings/`](reproducibility/b_generate_inputs/ii_generate_embeddings/)
and [`probe_embeddings/`](reproducibility/c_run_prediction/probe_embeddings/)
for models using a single NAIP, Sentinel, or Landsat image per survey, optionally
with [expert features](reproducibility/expert_features/README.md) and
[rasters](reproducibility/rasters/README.md). Users with other inputs can supply
embeddings or predictions through the two commands above.

# Reproduce Paper Results

The pipeline in [`reproducibility/`](reproducibility/README.md) builds the benchmark,
generates imagery and embeddings, runs prediction experiments, and computes metrics.

```text
reproducibility/
├── a_make_benchmark/   # Clean surveys, assign labels, create splits
├── b_generate_inputs/ # Download imagery and generate features
├── c_run_prediction/  # Train probes and fine-tune image models
├── d_analyze_results/ # Evaluate predictions and expert maps
├── model_weights/    # Pretrained models
├── expert_features/  # Raster baseline inputs
└── rasters/          # BioClim inputs and California boundary
```

See the [reproduction guide](reproducibility/README.md) for setup, commands, and outputs.

# Remote Sensing Imagery
If you want to train a model with the same remote sensing imagery or pull the same imagery used in the VegBench paper,
it is available on [HuggingFace](https://huggingface.co/datasets/elenagsierra/VegBench)

# Citation & License
Follow the citation guide at [vegbench.csail.mit.edu/#data-citation](https://vegbench.csail.mit.edu/#data-citation)

VegBench License:[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Code License: [MIT](https://opensource.org/license/mit)
