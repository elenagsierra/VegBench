# Evaluate predictions and embeddings

Install from the cloned `vegbench/` repository using Python 3.12:

```bash
python3 -m pip install .
```

First download the benchmark and prepare the inputs relevant to your model.
The current benchmark is [a_make_benchmark/ii_split/benchmark.csv](../reproducibility/a_make_benchmark/ii_split/benchmark.csv).
The commands also accept a local copy of the benchmark.

Choose imagery, hosted representations, coordinates, or other features suitable
for your model, including your own imagery or time series. The inference code
accepts the resulting inputs from the user:

| Input | Command | Training performed by VegBench |
| --- | --- | --- |
| Per-survey test prediction CSV | `evaluate` | None; evaluates your already trained model's predictions. |
| Survey embedding NPZ or Parquet | `embeddings` | Fits and selects standard probes, then evaluates predictions. |

See the reproducibility [imagery](../reproducibility/b_generate_inputs/i_download_imagery/README.md)
and [embedding](../reproducibility/b_generate_inputs/ii_generate_embeddings/README.md)
generators for available inputs. Benchmark/imagery downloads are available from [HuggingFace](https://huggingface.co/datasets/elenagsierra/VegBench)
to use the same imagery used in the benchmark paper.

## Evaluate your model's test predictions

Train on the benchmark training split and use validation macro-F1 for model and
checkpoint selection to follow the paper protocol. Export predictions for all
labeled test surveys.

```bash
vegbench evaluate \
  --benchmark benchmark.csv \
  --predictions predictions.csv \
  --target alliance \
  --output-dir outputs/my_model/metrics
```

**Test predictions, the benchmark, and a target are sufficient for the standard
full-training comparison.** No run configuration file, model checkpoint, training
predictions, or validation predictions are required.

The minimal CSV is:

```csv
survey_point_id,predicted_label
SURVEY_ID_1,Alliance name A
SURVEY_ID_2,Alliance name B
```

Use exact benchmark label strings and string IDs matching `SurveyID`. The evaluator
derives truth, split membership, class vocabulary, hierarchy, and training-class
coverage from the benchmark. Supplied truth/split/index columns are ignored.
Both `test_strat` and `test_aa` are scored separately, along with combined test.
Known rows outside the selected test cohort are ignored; missing test rows,
duplicate IDs, unknown IDs, or unknown predicted labels are errors.

For ranking metrics, add consecutive columns `predicted_label_2`,
`predicted_label_3`, … through a maximum of `predicted_label_30`. Labels must be
ranked and distinct. Blank trailing ranks are accepted once the training
vocabulary is exhausted. Column order does not determine rank. Confidence scores
are optional and are not needed for the current metrics.

Top-1-only files produce classification and applicable hierarchy metrics.
Top-5/10/30 metrics are included only when enough ranked labels are supplied.

### Evaluate multiple hierarchy levels

If your model predicts levels independently, provide one CSV per level and run
`evaluate --target LEVEL` for each, using a separate output directory. For example:

```bash
vegbench evaluate --benchmark benchmark.csv --predictions group_predictions.csv \
  --target group --output-dir outputs/my_model/group
```

To derive higher levels from the top alliance prediction instead:

```bash
vegbench evaluate --benchmark benchmark.csv --predictions alliance_predictions.csv \
  --target alliance --fill-in-up --output-dir outputs/my_model/alliance
```

`--fill-in-up` evaluates alliance and its six ancestors: group, macrogroup,
division, formation, formation subclass, and formation class. Association is
finer than alliance and requires separate predictions. Parent mapping uses the
shared scorer's modal hierarchy paths, preferring training observations. Missing
parents cause a validation error; the command does not invent parent labels.

Derived predictions are saved in `filled_in/<target>/test_predictions.csv`,
with metrics and confusion matrices beside them. The root `run_metrics.csv`
combines all levels and distinguishes `analysis=direct` from
`analysis=alliance_rollup`. These are predictions inherited from an alliance
model, rather than separately trained classifiers at each level.

### Training subsets and comparison settings

By default, scoring assumes the full labeled training split and `fixed_all_years`.
Extra information is needed only when that assumption changes:

| Setting | Flags | Purpose |
| --- | --- | --- |
| Standard reduced training budget | `--budget 0.2 --seed 0` | Reconstruct the research sampler's training membership and class coverage. The seed is required for a reduced budget. |
| Custom training subset | `--train-ids train_ids.csv` | Use the labeled training IDs; CSV column `survey_point_id` or `SurveyID`. Cannot be combined with a reduced budget. |
| Temporal comparison | `--regime fixed_s2` or `--regime coregistered_s2` | Select the same 2017+ benchmark cohort used by temporal experiments. |
| Run identification | `--model-name my_model --source naip --seed 0` | Optional labels for reporting; these do not train a model or verify its training procedure. |

## Train standard probes on your embeddings

Generate one frozen embedding per survey in the selected benchmark cohort,
including train, validation, and test. VegBench fits the downstream classifier
and selects hyperparameters using validation macro-F1.

```bash
python3 -m pip install '.[embeddings]'

vegbench embeddings \
  --benchmark benchmark.csv \
  --embeddings my_embeddings.parquet \
  --model-name my_encoder --source naip \
  --output-root outputs/my_encoder
```

Supported formats:

- **Parquet:** one unique string `survey_point_id` column and finite numeric
  columns named `feature_0`, `feature_1`, … . For another numbered naming scheme,
  use `--feature-prefix A` to select `A00`, `A01`, … in numeric order, or
  `--feature-prefix embedding_` for `embedding_0000`, `embedding_0001`, … .
  For arbitrary names, use `--feature-columns first_column second_column` in the
  intended order. Prefix and explicit-column selection are mutually exclusive.
  Other columns are ignored; label and split columns cannot be selected as features.
- **NPZ:** a one-dimensional string array `survey_point_id` and an N × D numeric
  array `embeddings`.

### Probe settings

The default grid uses all eight hierarchy targets: formation_class,
formation_subclass, formation, division, macrogroup, group, alliance, and
association. It trains linear probes with the full training budget, seeds 0/1/2,
and `fixed_all_years`: **24 runs**, with independent classifier selection for
each target and seed. The full labeled training split for each target is used;
surveys missing that target are excluded by the shared protocol.

Use `--targets alliance` to run just alliance, or list your selected levels.
Additional supported targets are cwhr, calveg, and whr13. Probes are linear, mlp,
random_forest, knn, nearest_neighbors, and lightgbm. Use space-separated values
to select the grid. The AlphaEarth example above explicitly selects alliance;
omit `--targets alliance` to use the full default hierarchy.

Use `--mode plan` to inspect the grid and `--mode check` to also validate embedding
coverage without training or writing files. `--fix-hyperparameters` uses the
existing fixed probe settings instead of validation search. `--csv-only` omits
model files. Existing run directories require `--overwrite` to train again.

Temporal regimes require `SurveyDate` or the release's `survey_year_ge_2017`
column, and use budget 1. Supply fixed and coregistered embedding files in
separate invocations. A fixed file can cover both `fixed_all_years` and `fixed_s2`.
Missing cohort surveys, nonfinite features, and unknown IDs are errors; extra
embeddings for other known benchmark cohorts are reported and ignored.

## Optional model PRs and shared imagery

Model PRs can contribute a folder with `generate_embeddings.py` and model/input
instructions under
[`ii_generate_embeddings/`](../reproducibility/b_generate_inputs/ii_generate_embeddings/),
plus a folder with `embedding.json` under
[`probe_embeddings/`](../reproducibility/c_run_prediction/probe_embeddings/).
This contribution route is for models using a single NAIP, Sentinel, or Landsat
image per survey, optionally with
[expert features](../reproducibility/expert_features/README.md) or
[rasters](../reproducibility/rasters/README.md).

[HuggingFace imagery](https://huggingface.co/datasets/elenagsierra/VegBench) and a shared loader would support this optional generation
workflow. The public `embeddings` and `evaluate` commands also accept artifacts
from models using other data, without adding a model folder to the repository.

## Outputs and implementation

Prediction evaluation writes `run_metrics.csv`, `metrics.json` with input hashes
and training membership, and per-cohort confusion matrices under `--output-dir`.
Metrics include precision, recall, F1, balanced/chance-adjusted balanced accuracy,
available top-k accuracy, and applicable hierarchical F1 and alliance AA scores.

Embedding runs save the existing research artifacts: configuration, class mapping,
training IDs, hyperparameter search/selection, train/validation/test prediction
CSVs, and optionally `model.joblib`. They then run the existing numerical analysis.

```text
OUTPUT_ROOT/
├── benchmarks/<benchmark_hash>/<regime>/benchmark.csv
├── predictions/<model>/<regime>/<source>/<probe>/<target>/budget_NNN/seed_N/
└── metrics/                # run_metrics.csv and metrics/confusions per run
```

The source is in `inference/src/vegbench/`: `cli.py`, `benchmark.py`,
`predictions.py`, and `embeddings.py`. Packaging maps the existing
`reproducibility/c_run_prediction/` and `d_analyze_results/` Python modules to
`vegbench.core` and `vegbench.analysis`. Both interfaces execute the same protocol,
probe training, and scoring functions. Tests are in `inference/tests/`.

The base install contains numerical evaluation dependencies. `[embeddings]` adds
probe/input dependencies. The full reproduction environment remains the default
`uv` dependency group, so existing `uv run path/to/script.py` workflows retain
their model-generation dependencies.
