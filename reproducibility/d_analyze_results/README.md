# Analyze results

Run commands from `vegbench/` after the [prediction stage](../c_run_prediction/README.md).

## Steps

1. Ensure the prediction or cross-input inference runs you want to analyze are complete
   and their prediction CSVs and metadata are correctly stored.

2. Compute prediction metrics:

   ```bash
   uv run reproducibility/d_analyze_results/compute_metrics.py
   ```

   This reads `c_run_prediction/results/` and `cross_input_results/`
   when necessary. It writes `run_metrics.csv`, plus per-run metrics and
   confusion matrices under `d_analyze_results/metrics/`. Cross-input outputs
   go under `metrics/cross_input/`.

3. Score expert maps on accuracy-assessment surveys with map labels:

   ```bash
   uv run reproducibility/d_analyze_results/compute_map_accuracy.py
   ```

   This uses benchmark map labels and `reference.csv`.
   Outputs go to `d_analyze_results/map_metrics/`.

4. Review `metrics/run_metrics.csv` and the map summaries. Prediction metrics
   include train, validation, combined test, and stratified + accuracy assessment test.

## Paths and accuracy metric details

Use `--results-root PATH` or `--output-dir PATH` to change the location of the results directory.
Use `--cross-input-root PATH` if cross-imagery runs are stored elsewhere.
Passing `cross_input_results/` directly as `--results-root` analyzes it alone.
Summary rows and metrics JSONs record `training_regime`, `training_run`,
`training_data_variant`, `test_data_variant`, and `inference_only`. Inference-only
runs require only test predictions, classes, and saved training IDs.
Accuracy metrics include precision, recall, F1, and top-1/5/10/30 accuracy for train,
validation, combined test, and each test split (`test_strat` and `test_aa`)
in `test_predictions.csv`. The `split` column in `run_metrics.csv` identifies each
result; `test_type` labels the test summaries as `strat`, `acc`, or `combined`.
Each test split also gets its own confusion matrix. When the saved benchmark has survey dates,
`test_2017plus` additionally pools both test partitions from 2017 onward before computing metrics. 


Map outputs go to `d_analyze_results/map_metrics/`: per-survey scores,
overall and per-project accuracy, and mean alliance recall are reported. 
 Add `--project-codes SSNF` to select a specific project's results.
