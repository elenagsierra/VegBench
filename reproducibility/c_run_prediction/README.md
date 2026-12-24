# Run prediction experiments

Run commands from `vegbench/` after the [project setup](../README.md) and
[embedding generation](../b_generate_inputs/ii_generate_embeddings/README.md).

## Steps

1. Choose your experiment selection using the options below. With no selection
   flags, the default includes probes, image fine-tuning, classifier comparisons,
   and temporal experiments, requiring both fixed and coregistered inputs.

2. Preview the experiment job array:

   ```bash
   uv run reproducibility/c_run_prediction/launch.py --mode plan
   ```

   This prints job counts without writing files or launching jobs. Add `--verbose`
   to see the commands.

3. Check the same selection:

   ```bash
   uv run reproducibility/c_run_prediction/launch.py --mode check
   ```

   This writes suite identity and any derived temporal benchmark, but does not
   train or submit jobs. All pending selected inputs must pass checks first.

4. Train locally:

   ```bash
   uv run reproducibility/c_run_prediction/launch.py --mode run
   ```

   For cluster execution, use `--submitit` instead of `--mode run`. Configure
   resources in `.env`. Keep the same selection flags when planning, checking,
   and running. Compatible completed runs are skipped.

5. Follow the [analysis steps](../d_analyze_results/README.md) to score the saved
   prediction CSVs. See the resume and cross-input sections below for additional
   workflows.

## Selecting experiments

For a small selection of embedding probes:

```bash
uv run reproducibility/c_run_prediction/launch.py \
  --stages main-probes --embedding-models alphaearth olmoearth_v1_3 tessera_v1 \
  --targets alliance --budgets 1 --seeds 0 1 2 --submitit
```

Choose the **data source** first with `--sources`:
`naip`, `sentinel`, `landsat`, `hls`, or `global`. The default includes all five.
The filter applies to every selected model; unsupported combinations are skipped.
`global` means hosted multisensor, location or raster features without a single
imagery-source choice. Prithvi uses `hls`.

| Choice | Flag | What is trained? |
| --- | --- | --- |
| Saved features, e.g. DINOv3, AlphaEarth or a raster baseline | `--embedding-models` | A classifier on the existing feature vectors; the encoder stays frozen. |
| Classifier on those features | `--probes linear mlp ...` | The selected downstream classifier. |
| Network that reads imagery directly | `--image-models ResNet50 ViT-Large` | The image network is fine-tuned using benchmark labels. |

For example, probe saved DINOv3 NAIP features:

```bash
uv run reproducibility/c_run_prediction/launch.py \
  --sources naip --embedding-models dinov3 --stages main-probes \
  --targets alliance --budgets 1 --seeds 0 --mode check
```

For fine-tuning on those same NAIP images, use `--image-models ResNet50
--stages main-images` instead of `--embedding-models dinov3 --stages main-probes`.
Hosted AlphaEarth/OlmoEarth/TESSERA features use `--sources global`.

`--stages` selects **experiment bundles**, independently of source selection:

| Bundle | Experiments |
| --- | --- |
| `main-probes` | Train `--probes` on saved features for the selected targets and budgets. |
| `main-images` | Fine-tune `--image-models` directly on RGB tiles. |
| `probe-comparison` | Compare MLP, random forest and cosine 1-NN on alliance. |
| `temporal-probes` | Probe fixed versus survey-date features on the same 2017+ cohort. |
| `temporal-images` | Fine-tune image networks for that temporal comparison. |
| `multispectral` | Fine-tune image networks using all available bands. |

The default includes the first five bundles; multispectral training is opt-in.
To run only probes, specify `--stages main-probes`.
`--regimes fixed_all_years fixed_s2 coregistered_s2` controls date/cohort choices.
`--targets`, `--temporal-targets`, `--budgets`, and `--seeds` control the grid.
`--fix-hyperparameters` uses fixed probe settings instead of validation search;
`--rerun-completed` recomputes existing results.

Defaults use 11 targets, training fractions 0.2/0.4/0.6/0.8/1.0 for alliance
and only 1.0 for other targets, seeds 0/1/2, linear main probes, and MLP/random-forest/cosine
nearest-neighbor comparisons on alliance. ResNet50 and ViT-Large retain their
original tuned training settings. Explicit `--budgets` values apply to all selected
targets; temporal runs always use budget 1.0.

The benchmark defaults to `a_make_benchmark/ii_split/benchmark.csv`. Temporal
regimes derive a 2017+ cohort under the output directory, keeping survey IDs and
split assignments. The separate zero-shot CSV is not merged. Validation macro-F1
selects hyperparameters and checkpoints during training. Final evaluation runs
separately in `d_analyze_results`, preserving training-class eligibility and
CWHR/CalVeg/WHR13 overlap rules. Predictions retain all rows in each split.

Inputs use the current embedding outputs and imagery manifest, including
four-frame HLS `prithvi_v2_hls` and hosted `olmoearth_v1_3`. Override paths with
`--benchmark`, `--embeddings-dir`, `--imagery-dir`, and `--output-root`.
Input directories are selected separately for each experiment:

| Regime | Imagery directory | Embedding directory |
| --- | --- | --- |
| `fixed_all_years` | `i_download_imagery/imagery_fixed/` | `ii_generate_embeddings/embeddings_fixed/` |
| `fixed_s2` | `i_download_imagery/imagery_fixed/` | `ii_generate_embeddings/embeddings_fixed/` |
| `coregistered_s2` | `i_download_imagery/imagery_coregistered/` | `ii_generate_embeddings/embeddings_coregistered/` |

Paths above are relative to `reproducibility/b_generate_inputs/`. Static baseline
features still use `embeddings_fixed/` in every regime. Input checks, local runs
and Submitit jobs all use these selections; no directory flags are needed for
the standard layout. Standalone image trainers use their `--data-variant` too.
`--embeddings-dir` (or `VEGBENCH_EMBEDDINGS_DIR`) overrides the **parent** of
both embedding directories. `--imagery-dir` (or `VEGBENCH_IMAGERY_DIR`) overrides
the imagery directory for **all selected regimes** and must contain `manifest.csv`
and its referenced tiles. CLI flags take precedence over environment or `.env`
values. Remove a shared imagery override to use separate mode directories.

Results default to `c_run_prediction/results/<regime>/`. Each run saves:

- `train_predictions.csv`, `val_predictions.csv`, `test_predictions.csv`: true labels,
  top-30 predicted labels and confidence scores. Ranks beyond the model's class
  count are blank. The `split` column preserves benchmark membership. Both
  `test_strat` and `test_aa` are included in `test_predictions.csv`; benchmarks
  using `test` are supported too.
- `checkpoint.pt` for image models or `model.joblib` for probes.
- Configuration, class mapping, budgeted train IDs, and model-selection records.

Add `--csv-only` to omit model files while keeping predictions and metadata.
Prediction saving uses one format: each split CSV includes cohort membership,
ground truth, and top-30 predicted labels and confidence scores. Metrics and
confusion matrices are saved only by the analysis stage. There is no output
schema version or conversion of older prediction formats.
Validation macro-F1 is still used for model selection; final metrics and confusion
matrices are computed afterward:

```bash
uv run reproducibility/d_analyze_results/compute_metrics.py
```

Analysis outputs go to `d_analyze_results/metrics/`, leaving prediction runs unchanged.
Logs are under `results/submitit/`. Completed compatible runs are skipped;
regenerating embeddings in place requires `--rerun-completed`.

All scripts use the root project environment and dependencies in `pyproject.toml`.
Run them with `uv run path/to/script.py`; no dependency groups or separate environments are needed.

POLARIS, WERK lidar, Copernicus elevation, and coordinates are static features.
All regimes reuse their `embeddings_fixed/` tables; only the benchmark cohort
changes for temporal runs. Hosted and imagery embeddings still use the requested
fixed or coregistered variant.

CALVEG, CWHR, and WHR13 overlap checks recognize comma- and semicolon-separated
alternatives. Validation model selection also uses this rule.

For CALVEG, CWHR, and WHR13, classes are individual component labels. A survey
can have several accepted positives; the model returns one highest-scoring label.
Training keeps each survey once: probes learn multi-positive binary targets
(native multi-output where supported, otherwise one-vs-rest), and image models
use binary cross-entropy. Positive scores are normalized for ranking/confidence.

`classes.csv` contains individual labels. Prediction CSVs preserve the full
`true_label` string and a JSON `true_label_indices` list; the singular
index is only a representative. Training IDs likewise retain `label_indices`.
Any accepted prediction is fully correct. Budgets count surveys, not expanded
labels.


### Resuming interrupted experiments

Image trainers automatically resume from `resume.pt` in the experiment directory.
After each completed training/validation epoch this file atomically saves current
weights, AdamW and scheduler state, early-stopping counters, the best weights,
random state, and epoch history. `epoch_history.csv` is also refreshed each epoch.
A restart repeats only the unfinished epoch. Data-loader workers are recreated
and seeded each epoch so their augmentation state does not depend on earlier
worker lifetimes. GPU operations may still have platform-dependent numerical
variation. The final `checkpoint.pt` remains the best model used for prediction.

Embedding probes save `sweep_resume.joblib` and update `hyperparameter_search.csv`
after each completed candidate. Restarting skips those candidates and restores
the best fitted estimator. An interrupted candidate starts its fit again;
scikit-learn optimizer iterations are not checkpointed. Feature loading and
preprocessing are repeated on restart.

Resume files include an experiment fingerprint covering configuration, selected
rows/labels, and source feature-file or imagery-manifest size/modification time.
An incompatible checkpoint raises an error before output metadata is overwritten.
Imagery tiles are assumed immutable while a run is in progress. To deliberately
start an incomplete experiment fresh, remove its `resume.pt` or
`sweep_resume.joblib` first. `--rerun-completed` reruns completed experiments;
incomplete experiments still resume. Use only one job per experiment directory.
Only load checkpoint files produced by trusted runs.

Submitit submissions use a checkpointable command wrapper and request Slurm
requeue eligibility by default (`SUBMITIT_SLURM_REQUEUE=false` opts out).
`SUBMITIT_MAX_NUM_TIMEOUT` controls timeout retries (default 20); preemptions
are handled separately by Submitit. Actual preemption requeues depend on cluster
policy and signal delivery. If a job is killed without requeue, submitting the
same experiment again still resumes from disk. Code updates do not retrofit the
wrapper or recovery state into already-running jobs.

Resume files persist through prediction generation and are removed only after
successful completion, including under `--csv-only`. Image progress files include
optimizer state and both current/best weights, so allow several GB per active
ViT run plus space for an atomic replacement. Existing best-weight-only checkpoints
cannot restore an interrupted optimizer. These changes take effect for newly
started training processes; older jobs must be resubmitted to use them.

### Cross-input inference on 2017+ test surveys

Evaluate every completed, full-budget alliance model from all three regimes
using the opposite input variant, without training again:

```bash
uv run reproducibility/c_run_prediction/cross_input.py --mode check
uv run reproducibility/c_run_prediction/cross_input.py --submitit
```

`fixed_all_years` and `fixed_s2` models receive coregistered inputs;
`coregistered_s2` models receive fixed inputs. Discovery includes all saved probes,
image models, sources, and seeds with alliance budget 1.0 and a completion marker.
Static features continue to use their fixed tables. Runs saved with `--csv-only`
need their trained model restored before they can be evaluated.

MOSAIKS keeps the random filter bank used to train each classifier and applies
it to the opposite imagery during inference. New coregistered feature generation
shares the fixed bank; older classifiers may have used a separate coregistered
bank, so cross-input inference explicitly retains the training encoder.
These jobs request a GPU for feature extraction and save the filter checkpoint
and its hash in the inference configuration. Existing MOSAIKS cross-input runs
without this extraction metadata are recomputed automatically; the original
training embeddings and classifiers remain unchanged.

The default mode is a read-only plan. Use `--mode run` for sequential local
inference, `--regimes`, `--models` (embedding names or `ResNet50`/`ViT-Large`),
`--sources`, or `--seeds` to narrow the selection, and `--verbose` to print commands.
`--results-root` chooses the training results; `--embeddings-dir` overrides the
parent of both embedding directories. Remove `VEGBENCH_IMAGERY_DIR` for image
runs so fixed and coregistered tiles come from their separate directories.

Submission first checks every selected input. `CHECK` and `OK` lines report this
phase; no Slurm jobs exist until it finishes. Keep the launcher session alive
until it prints submitted job IDs. Submitted jobs use the name
`vegbench-cross-input`; monitor them with `squeue -u "$USER" -n vegbench-cross-input`.

Each run uses its saved benchmark and retains only labeled `test`, `test_strat`,
and `test_aa` surveys dated 2017 or later. Original split membership, the trained
class vocabulary, fitted preprocessing, and training-class eligibility are
preserved. `--benchmark` can override the saved benchmark. Missing opposite inputs
fail checks before any inference jobs start.

Outputs default to `c_run_prediction/cross_input_results/<training-regime>/`,
mirroring each training run's remaining path. They contain `test_predictions.csv`
in the usual top-30 format, copied `classes.csv` and `train_ids.csv`, configuration
with training/input provenance, and a completion marker. Training artifacts are
left intact. Compatible completed inference runs are skipped; use
`--rerun-completed` after changing tiles in place. Metrics support these test-only
runs:

```bash
uv run reproducibility/d_analyze_results/compute_metrics.py \
  --results-root reproducibility/c_run_prediction/cross_input_results \
  --output-dir reproducibility/d_analyze_results/metrics/cross_input
```
