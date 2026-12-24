"""Plan, check, run locally, or submit VegBench prediction experiments."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from dotenv import load_dotenv

from paths import DEFAULT_BENCHMARK, DEFAULT_OUTPUT, REPO_ROOT, imagery_root
from multilabel_utils import evaluation_match, training_label_indices, uses_label_overlap
from prediction_utils import TARGET_COLUMNS, load_splits, select_training_budget, PREDICTION_TOP_K

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'probe_embeddings'))
from classifiers import PROBES, hyperparameter_candidates
from probing_utils import discover_embedding_configs, load_features, attach_features, result_directory
from probing_utils import resolved_feature_paths, pipeline_version_for
from slurm_utils import step_parameters, ResumableCommand

STAGES = ('main-probes', 'main-images', 'probe-comparison', 'temporal-probes', 'temporal-images', 'multispectral')
REGIMES = ('fixed_all_years', 'fixed_s2', 'coregistered_s2')
DEFAULT_STAGES = STAGES[:-1]
DEFAULT_BUDGETS = (.2, .4, .6, .8, 1.)
SOURCES = ('naip', 'sentinel', 'landsat', 'hls', 'global')
STAGE_HELP = '''Experiment bundles (--stages):
  main-probes        Fit classifiers on saved embeddings/features.
  main-images        Fine-tune ResNet50/ViT-Large on RGB imagery.
  probe-comparison   Compare MLP, random forest and cosine 1-NN on alliance.
  temporal-probes    Probe fixed versus survey-date features on 2017+ surveys.
  temporal-images    Fine-tune image networks for the same temporal comparison.
  multispectral     Fine-tune image networks using all available bands.

Data selection is independent: --sources chooses the input data and
--embedding-models/--image-models choose the representations or networks.
Use hls for Prithvi; global for hosted multisensor/location/raster features.
'''


@dataclass
class Job:
    stage: str
    regime: str
    model: str
    source: str
    target: str
    benchmark: Path
    variant: str
    command: list[str]
    output: Path
    expected: dict
    gpu: bool = False

    def complete(self):
        artifacts = ['selection.json', 'config.json', 'classes.csv', 'train_ids.csv',
                     'train_predictions.csv', 'val_predictions.csv', 'test_predictions.csv']
        if not self.expected['csv_only']:
            artifacts.append('checkpoint.pt' if self.gpu else 'model.joblib')
        if not all((self.output / name).is_file() for name in artifacts):
            return False
        try:
            saved = json.loads((self.output / 'config.json').read_text())
        except (OSError, ValueError):
            return False
        return all(saved.get(key) == value for key, value in self.expected.items())


def configs():
    return discover_embedding_configs(HERE / 'probe_embeddings', REPO_ROOT)


def build_jobs(args):
    adapters = configs()
    models = [name for name in (args.embedding_models or list(adapters)) if name not in args.exclude_embedding_models]
    full = args.benchmark.resolve()
    s2 = args.output_root / 'benchmarks/survey2017plus.csv'
    jobs = []

    def target_budgets(target, budgets):
        if budgets is not None:
            return budgets
        return DEFAULT_BUDGETS if target == 'alliance' else (1.,)

    def probes(stage, regime, benchmark, variant, probes, targets, budgets, selected):
        for name in selected:
            config = adapters[name]
            sources = [source for source in args.sources if source in config.sources]
            for source in sources:
                for probe in probes:
                    for target in targets:
                        for budget in target_budgets(target, budgets):
                            for seed in args.seeds:
                                out = args.output_root / regime / 'probe_embeddings'
                                command = [sys.executable, str(HERE / 'probe_embeddings/train.py'),
                                           '--benchmark', str(benchmark), '--data-variant', variant,
                                           '--embedding-model', name, '--source', source, '--probe', probe,
                                           '--target', target, '--budget', str(budget), '--seed', str(seed),
                                           '--output-root', str(out), '--workers', str(args.workers)]
                                if args.csv_only:
                                    command += ['--csv-only']
                                if args.fix_hyperparameters:
                                    command += ['--fix-hyperparameters']
                                expected = dict(evaluation_match=evaluation_match(target), prediction_top_k=PREDICTION_TOP_K, csv_only=args.csv_only, data_variant=variant, embedding_model=name, source=source,
                                                probe=probe, target=target, budget=budget, seed=seed,
                                                fix_hyperparameters=args.fix_hyperparameters, benchmark=str(benchmark))
                                paths = resolved_feature_paths(config, source, variant, configs=adapters)
                                expected['embeddings'] = str(paths[0]) if len(paths) == 1 else [str(path) for path in paths]
                                expected['pipeline_version'] = pipeline_version_for(config, source, configs=adapters)
                                output = result_directory(out, name, benchmark, source, probe, target, budget, seed)
                                jobs.append(Job(stage, regime, name, source, target, benchmark, variant, command, output, expected))

    def images(stage, regime, benchmark, variant, targets, budgets, all_bands=False):
        tiles_root = imagery_root(data_variant=variant).resolve()
        manifest = tiles_root / 'manifest.csv'
        for model in args.image_models:
            for source in args.sources:
                if source not in ('naip', 'sentinel', 'landsat'):
                    continue
                for target in targets:
                    for budget in target_budgets(target, budgets):
                        for seed in args.seeds:
                            out = args.output_root / regime / model
                            # Retain the paper runner's model-specific training settings.
                            lr, decay, smoothing, batch, scheduler = ((1e-4, 1e-4, 0., 32, 'cosine')
                                if model == 'ResNet50' else (1e-5, 1e-2, .1, 16, 'constant'))
                            command = [sys.executable, str(HERE / f'baselines/{model}/train.py'),
                                       '--benchmark', str(benchmark), '--data-variant', variant,
                                       '--manifest', str(manifest), '--tiles-root', str(tiles_root),
                                       '--source', source, '--target', target, '--budget', str(budget),
                                       '--seed', str(seed), '--output-root', str(out), '--workers', str(args.workers),
                                       '--epochs', str(args.epochs), '--patience', str(args.patience),
                                       '--learning-rate', str(lr), '--weight-decay', str(decay),
                                       '--label-smoothing', str(smoothing), '--batch-size', str(batch),
                                       '--scheduler', scheduler, '--min-learning-rate', '0',
                                       '--all-bands' if all_bands else '--rgb-only', '--device', args.device]
                            if args.csv_only:
                                command += ['--csv-only']
                            # Same output layout as the original image trainers.
                            tag = 'all_bands' if all_bands else 'rgb'
                            output = out / benchmark.parent.name / source / tag / target / f'budget_{round(budget*100):03d}' / f'seed_{seed}'
                            expected = dict(evaluation_match=evaluation_match(target), prediction_top_k=PREDICTION_TOP_K, csv_only=args.csv_only, data_variant=variant, source=source, target=target, budget=budget,
                                            seed=seed, all_bands=all_bands, resize=False, epochs=args.epochs,
                                            patience=args.patience, learning_rate=lr, weight_decay=decay,
                                            label_smoothing=0.0 if uses_label_overlap(target) else smoothing, batch_size=batch, scheduler=scheduler,
                                            benchmark=str(benchmark), manifest=str(manifest),
                                            imagery_preprocessing='reflectance_224_v1')
                            jobs.append(Job(stage, regime, model, source, target, benchmark, variant, command, output, expected, True))

    if 'main-probes' in args.stages:
        probes('main-probes', 'fixed_all_years', full, 'fixed', args.probes, args.targets, args.budgets, models)
    if 'main-images' in args.stages:
        images('main-images', 'fixed_all_years', full, 'fixed', args.targets, args.budgets)
    if 'probe-comparison' in args.stages:
        comparison_models = [name for name in models if name != 'mosaiks']
        probes('probe-comparison', 'fixed_all_years', full, 'fixed',
               ['mlp', 'random_forest', 'nearest_neighbors'], ['alliance'], args.budgets, comparison_models)
    for regime, variant in [('fixed_s2', 'fixed'), ('coregistered_s2', 'coregistered')]:
        if 'temporal-probes' in args.stages:
            probes('temporal-probes', regime, s2, variant, args.probes, args.temporal_targets, [1.], models)
        if 'temporal-images' in args.stages:
            images('temporal-images', regime, s2, variant, args.temporal_targets, [1.])
    if 'multispectral' in args.stages:
        images('multispectral', 'fixed_all_years', full, 'fixed', args.targets, args.budgets, True)
    selected = [job for job in jobs if job.regime in args.regimes]
    # Overlapping stage selections may request the same probe; run it once.
    return list({job.output: job for job in selected}.values())


def prepare_suite(args, jobs):
    """Record split identity and derive the 2017+ cohort without resplitting."""
    args.output_root.mkdir(parents=True, exist_ok=True)
    identity = {'benchmark': str(args.benchmark.resolve()),
                'benchmark_sha256': hashlib.sha256(args.benchmark.read_bytes()).hexdigest()}
    path = args.output_root / 'suite_identity.json'
    if path.exists() and json.loads(path.read_text()) != identity:
        raise ValueError('Benchmark changed; choose another --output-root')
    path.write_text(json.dumps(identity, indent=2) + '\n')
    if any(job.regime != 'fixed_all_years' for job in jobs):
        import pandas as pd
        frame = pd.read_csv(args.benchmark, dtype={'SurveyID': str}, low_memory=False)
        dates = pd.to_datetime(frame.SurveyDate, errors='coerce', utc=True, format='mixed')
        frame = frame.loc[dates.dt.year.ge(2017)]
        target = args.output_root / 'benchmarks/survey2017plus.csv'
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix('.tmp.csv')
        frame.to_csv(temporary, index=False)
        temporary.replace(target)
        print(f'Temporal cohort: {len(frame):,} surveys; original splits preserved', flush=True)


def check_jobs(jobs):
    """Check each input combination once, before running or submitting any jobs."""
    adapters = configs()
    groups = {}
    for job in jobs:
        groups.setdefault((job.model, job.source, job.benchmark, job.variant, job.gpu), set()).add(job.target)
    failed = False
    for (model, source, benchmark, variant, gpu), targets in groups.items():
        try:
            splits = [load_splits(benchmark, target) for target in sorted(targets)]
            frames = [frame for split in splits for frame in (split.train, split.val, split.test)]
            if gpu:
                import pandas as pd
                from imagery_utils import read_tile_manifest, attach_tiles, TileDataset
                root = imagery_root(data_variant=variant).resolve()
                manifest = read_tile_manifest(root / 'manifest.csv', source, variant)
                rows = pd.concat(frames, ignore_index=True).drop_duplicates('survey_point_id')
                rows = attach_tiles(rows, manifest, source, root)
                for all_bands in {job.expected['all_bands'] for job in jobs if job.gpu and job.model == model and job.source == source}:
                    dataset = TileDataset(rows, source, all_bands, False, None)
                    dataset[0]
            else:
                by_target = dict(zip(sorted(targets), splits))
                for job in jobs:
                    if (job.model, job.source, job.benchmark, job.variant, job.gpu) != (model, source, benchmark, variant, gpu):
                        continue
                    train = select_training_budget(by_target[job.target].train, job.expected['budget'], job.expected['seed'])
                    if len(training_label_indices(train)) < 2:
                        raise ValueError(f'{job.target} budget {job.expected["budget"]} has fewer than two training classes')
                    hyperparameter_candidates(job.expected['probe'], len(train), job.expected['fix_hyperparameters'])
                loaded = load_features(adapters[model], source, variant, configs=adapters)
                for frame in frames:
                    attach_features(frame, loaded.frame, loaded.columns, preserve_types=loaded.requires_preprocessing)
            print(f'OK {model}/{source}/{variant}: {benchmark}', flush=True)
        except (OSError, ValueError, KeyError) as error:
            print(f'FAIL {model}/{source}/{variant}: {error}', flush=True)
            failed = True
    return not failed


def resources(args, gpu):
    gpu = gpu and args.device != 'cpu'
    parameters = dict(name='vegbench-prediction', timeout_min=int(os.environ.get('SUBMITIT_TIMEOUT_MIN', 300)),
                      mem_gb=float(os.environ.get('SUBMITIT_SLURM_MEM', '24GB').upper().removesuffix('GB').removesuffix('G')),
                      cpus_per_task=args.workers, gpus_per_node=int(os.environ.get('SUBMITIT_SLURM_GPUS', 1)) if gpu else 0,
                      **step_parameters(gpu=gpu))
    for name in ['ACCOUNT', 'PARTITION', 'QOS']:
        value = args.qos if name == 'QOS' and args.qos else os.environ.get('SUBMITIT_SLURM_' + name)
        if value:
            parameters['slurm_' + name.lower()] = value
    if os.environ.get('SUBMITIT_SLURM_REQUEUE', 'true').lower() in {'1', 'true', 'yes'}:
        parameters['slurm_additional_parameters'] = {'requeue': True}
    return parameters


def main(argv=None):
    load_dotenv(REPO_ROOT / '.env', override=False)
    adapters = configs()
    parser = argparse.ArgumentParser(description=__doc__, epilog=STAGE_HELP,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--benchmark', type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--mode', choices=['plan', 'check', 'run', 'submit'], default='plan')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--check-only', action='store_true', help='Alias for --mode check')
    parser.add_argument('--verbose', action='store_true', help='Print every planned training command')
    parser.add_argument('--submitit', action='store_true', help='Alias for --mode submit')
    parser.add_argument('--sources', nargs='+', choices=SOURCES, default=list(SOURCES),
                        help='Filter input data for every selected model; default: all sources')
    parser.add_argument('--stages', nargs='+', choices=STAGES, default=list(DEFAULT_STAGES),
                        help='Choose experiment bundles, not data sources; see descriptions below')
    parser.add_argument('--regimes', nargs='+', choices=REGIMES, default=list(REGIMES))
    parser.add_argument('--embedding-models', nargs='+', choices=sorted(adapters),
                        help='Saved embedding/feature tables to read; only the downstream classifier is trained')
    parser.add_argument('--exclude-embedding-models', nargs='+', choices=sorted(adapters), default=[])
    parser.add_argument('--image-models', nargs='+', choices=['ResNet50', 'ViT-Large'], default=['ResNet50', 'ViT-Large'],
                        help='ImageNet-pretrained networks fine-tuned directly on NAIP/Sentinel/Landsat tiles')
    parser.add_argument('--targets', nargs='+', choices=TARGET_COLUMNS, default=list(TARGET_COLUMNS))
    parser.add_argument('--temporal-targets', nargs='+', choices=TARGET_COLUMNS, default=['alliance'])
    parser.add_argument('--probes', nargs='+', choices=PROBES, default=['linear'])
    parser.add_argument('--budgets', nargs='+', type=float,
                        help='Override training fractions for all selected targets; default: '
                             '0.2/0.4/0.6/0.8/1 for alliance, 1 for other targets (temporal runs always use 1)')
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--fix-hyperparameters', action='store_true')
    parser.add_argument('--csv-only', action='store_true', help='Save predictions and metadata without model files')
    parser.add_argument('--rerun-completed', action='store_true')
    parser.add_argument('--qos')
    parser.add_argument('--workers', type=int, default=int(os.environ.get('SUBMITIT_CPUS_PER_TASK', 4)))
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--device', choices=['cpu', 'cuda', 'auto'], default='auto')
    parser.add_argument('--embeddings-dir', type=Path, help='Parent of embeddings_fixed/ and embeddings_coregistered/; each experiment selects its variant')
    parser.add_argument('--imagery-dir', type=Path, help='Shared override containing manifest.csv and tiles/; defaults to imagery_<variant>/ per experiment')
    args = parser.parse_args(argv)
    if args.check_only and (args.dry_run or args.submitit or args.mode not in {'plan', 'check'}):
        parser.error('--check-only cannot be combined with execution or dry-run flags')
    if args.check_only:
        args.mode = 'check'
    if args.submitit:
        if args.mode not in {'plan', 'submit'}:
            parser.error('--submitit conflicts with --mode')
        args.mode = 'submit'
    if args.dry_run:
        args.mode = 'plan'
    for key in ['stages', 'regimes', 'embedding_models', 'exclude_embedding_models', 'image_models', 'sources', 'targets', 'temporal_targets', 'probes', 'budgets', 'seeds']:
        values = getattr(args, key)
        if values and len(values) != len(set(values)):
            parser.error(f'Duplicate values in --{key.replace("_", "-")}')
    budgets = args.budgets if args.budgets is not None else DEFAULT_BUDGETS
    if any(not 0 < budget <= 1 for budget in budgets) or args.workers < 1 or args.epochs < 1 or args.patience < 1:
        parser.error('Budgets must be in (0,1]; workers, epochs and patience must be positive')
    if len({round(budget * 100) for budget in budgets}) != len(budgets) or any(seed < 0 for seed in args.seeds):
        parser.error('Budgets must have distinct percentage names, and seeds must be nonnegative')
    if not args.benchmark.is_file():
        parser.error(f'Benchmark not found: {args.benchmark}')
    args.output_root = args.output_root.resolve()
    if args.embeddings_dir:
        os.environ['VEGBENCH_EMBEDDINGS_DIR'] = str(args.embeddings_dir.resolve())
    if args.imagery_dir:
        os.environ['VEGBENCH_IMAGERY_DIR'] = str(args.imagery_dir.resolve())
    jobs = build_jobs(args)
    if not jobs:
        parser.error('No experiments match the selected stages, regimes, models and sources. '
                     'Hosted multisensor/location features use --sources global; Prithvi uses hls.')
    print(f'{len(jobs)} requested experiments', flush=True)
    if args.mode == 'plan':
        for key, count in Counter((job.stage, job.regime, job.model, job.source) for job in jobs).items():
            print(f'[{" / ".join(key)}] {count} jobs', flush=True)
        if args.verbose:
            for job in jobs:
                print(shlex.join(job.command), flush=True)
        return 0
    prepare_suite(args, jobs)
    jobs = [job for job in jobs if args.rerun_completed or not job.complete()]
    print(f'{len(jobs)} pending experiments', flush=True)
    if not check_jobs(jobs):
        parser.exit(1, 'Input checks failed; no experiments started.\n')
    if args.mode == 'check':
        return 0
    environment = os.environ.copy()
    environment.pop('VIRTUAL_ENV', None)
    if args.mode == 'run':
        for job in jobs:
            subprocess.run(job.command, cwd=REPO_ROOT, env=environment, check=True)
    else:
        import submitit
        import cloudpickle
        import slurm_utils
        cloudpickle.register_pickle_by_value(slurm_utils)
        cluster = 'debug' if os.environ.get('SUBMITIT_DEBUG', '').lower() in {'1', 'true', 'yes'} else 'slurm'
        for gpu in (False, True):
            group = [job for job in jobs if job.gpu == gpu]
            if not group:
                continue
            executor = submitit.AutoExecutor(folder=args.output_root / 'submitit/%j', cluster=cluster,
                slurm_max_num_timeout=int(os.environ.get('SUBMITIT_MAX_NUM_TIMEOUT', 20)))
            executor.update_parameters(**resources(args, gpu))
            # Inherit the worker's Slurm/CUDA allocation, not the launcher's.
            overrides = [f'{key}={value}' for key, value in environment.items() if key.startswith('VEGBENCH_')]
            with executor.batch():
                submitted = [executor.submit(ResumableCommand(
                    ['env', '-u', 'VIRTUAL_ENV', *overrides, *job.command], cwd=REPO_ROOT)) for job in group]
            for job, submitted_job in zip(group, submitted):
                print(f'{job.model}/{job.source}/{job.target}: job {submitted_job.job_id}', flush=True)
                if cluster == 'debug':
                    submitted_job.result()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
