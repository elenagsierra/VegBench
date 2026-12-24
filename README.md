![VegBench](./media/VegBenchHeaderDark.svg)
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

Test survey IDs and predicted labels are sufficient for full-training evaluation;
truth and cohort membership come from the benchmark. Reduced training budgets
require a budget and sampling seed; custom subsets require training IDs.
For independently predicted hierarchy levels, evaluate one CSV per level using
`--target LEVEL` and a separate `--output-dir`. Alternatively, add `--fill-in-up`
to alliance evaluation to derive and score its six ancestor levels. These outputs
are labeled as alliance-derived predictions; association requires its own predictions.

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

Parquet features default to `feature_0`, `feature_1`, …; use `--feature-prefix A`
for AlphaEarth's existing `A00`–`A63` columns. Add `--mode check` to validate
either route without training or writing results. See the
[inference guide](inference/README.md) for formats, an AlphaEarth example, and outputs.

## Optional model contributions

PRs can add model folders in
[`ii_generate_embeddings/`](reproducibility/b_generate_inputs/ii_generate_embeddings/)
and [`probe_embeddings/`](reproducibility/c_run_prediction/probe_embeddings/)
for models using a single NAIP, Sentinel, or Landsat image per survey, optionally
with [expert features](reproducibility/expert_features/README.md) and
[rasters](reproducibility/rasters/README.md). Share generation code and embedding
configuration; reuse the standard probes. Users with other inputs can supply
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

# Citation
Follow the citation guide at [vegbench.csail.mit.edu/#data-citation](https://vegbench.csail.mit.edu/#data-citation)