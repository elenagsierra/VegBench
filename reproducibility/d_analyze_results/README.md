# Analyze results

Run commands from `vegbench/` after the [prediction stage](../c_run_prediction/README.md).

## Steps

1. Finish the prediction or cross-input inference runs you want to analyze.
   Keep their prediction CSVs and metadata. Model files are not required;
   `--csv-only` prediction runs can be analyzed.

2. Compute prediction metrics:

   ```bash
   uv run reproducibility/d_analyze_results/compute_metrics.py
   ```

   This reads `c_run_prediction/results/` and its sibling `cross_input_results/`
   when present. It writes a combined `run_metrics.csv`, per-run metrics, and
   confusion matrices under `d_analyze_results/metrics/`. Cross-input outputs
   go under `metrics/cross_input/`.

3. Score expert maps on accuracy-assessment surveys with map labels:

   ```bash
   uv run reproducibility/d_analyze_results/compute_map_accuracy.py
   ```

   This uses benchmark map labels and `reference.csv`; a GeoPackage is not needed.
   Outputs go to `d_analyze_results/map_metrics/`.

4. Review `metrics/run_metrics.csv` and the map summaries. Prediction metrics
   include train, validation, combined test, and each available test cohort.

## Paths and scoring details

Use `--results-root PATH` or `--output-dir PATH` to change the locations.
Use `--cross-input-root PATH` if opposite-imagery runs are stored elsewhere.
Passing `cross_input_results/` directly as `--results-root` analyzes it alone.
Summary rows and metrics JSONs record `training_regime`, `training_run`,
`training_data_variant`, `test_data_variant`, and `inference_only`. Inference-only
runs require only test predictions, classes, and saved training IDs; models and
train/validation predictions are not loaded.
Metrics include precision, recall, F1, and top-1/5/10/30 accuracy for train,
validation, combined test, and each test cohort (`test_strat` and `test_aa`) present
in `test_predictions.csv`. The `split` column in `run_metrics.csv` identifies each
result; `test_type` labels the test summaries as `strat`, `acc`, or `combined`.
Each cohort also gets its own confusion matrix. Evaluation uses the original training-class eligibility
and overlapping-label rules.

When the saved benchmark has survey dates, `test_2017plus` additionally pools both
test partitions from 2017 onward before computing metrics. This makes native
all-years and cross-input results comparable by date. Each run still uses its
own training-class eligibility; the figure script further matches surveys across
all six training-regime/test-imagery setups before comparing them.

Top-30 CSVs support these classification and ranking metrics. Full-distribution
metrics such as log loss require all class probabilities and are not produced.

Prediction CSVs must include a valid `split` column and top-30 label columns.

The private figure entry points are `make_figures/data_figures.py` and
`make_figures/results_figures.py`, separate from this numerical analysis stage.

Map outputs go to `d_analyze_results/map_metrics/`: per-survey scores,
overall and per-project accuracy, mean alliance recall, and a reference-resolution
audit. Both all mapped AA surveys and the subset with training-covered truth
classes are reported. Add `--project-codes SSNF` to select a project.

Map parent labels come only from `reference.csv`; a GeoPackage is not needed.
Exact alliance matches score 5/5; other full hierarchical scores require all four parents to resolve.
Coverage counts and conservative partial-score lower bounds are saved separately.

Prediction analysis also computes balanced/chance-adjusted balanced accuracy.
When the saved benchmark includes its hierarchy, the supplied training-modal
hierarchy scoring adds hierarchical F1 and alliance AA scores (0–5 and 0–1).
`hierarchy_available` in each metrics JSON records whether hierarchy data was present.

For atomic CALVEG/CWHR/WHR13 runs, analysis reads the accepted-label index lists.
A survey is eligible if any positive label occurs in its budgeted training set;
any accepted top prediction receives full credit. For precision/recall/F1 and
confusion tables, each survey contributes one unit divided equally across its
eligible true labels. Correct predictions receive diagonal credit; incorrect
predictions contribute that unit to the predicted column. This avoids choosing
an arbitrary primary label and keeps fully correct alternatives at full credit.
