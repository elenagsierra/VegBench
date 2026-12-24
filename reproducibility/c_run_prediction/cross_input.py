"""Evaluate saved full-budget alliance models on opposite-variant 2017+ test inputs."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import sys

import pandas as pd
from dotenv import load_dotenv

from paths import DEFAULT_OUTPUT, REPO_ROOT, imagery_root
from prediction_utils import TEST_SPLITS, class_probabilities, save_json, save_predictions

HERE = Path(__file__).resolve().parent
# Saved probe estimators refer to these modules by their training-time names.
sys.path.insert(0, str(HERE / 'probe_embeddings'))
from probing_utils import attach_features, discover_embedding_configs, load_features

REGIMES = ('fixed_all_years', 'fixed_s2', 'coregistered_s2')
IMAGE_TRAINERS = {'ResNet50': 'ResNet50', 'ViT-L/16': 'ViT-Large', 'ViT-Large': 'ViT-Large'}


@dataclass
class Experiment:
    run: Path
    regime: str
    config: dict
    output: Path

    @property
    def variant(self):
        return 'fixed' if self.config['data_variant'] == 'coregistered' else 'coregistered'

    @property
    def gpu(self):
        return 'embedding_model' not in self.config

    @property
    def artifact(self):
        return self.run / ('checkpoint.pt' if self.gpu else 'model.joblib')

    @property
    def requires_gpu(self):
        return self.gpu or self.config.get('embedding_model') == 'mosaiks'


def discover_experiments(args):
    experiments = []
    for regime in args.regimes:
        root = args.results_root / regime
        paths = ([args.run_dir.resolve() / 'config.json'] if args.run_dir and
                 args.run_dir.resolve().is_relative_to(root) else
                 ([] if args.run_dir else sorted(root.rglob('config.json'))))
        for path in paths:
            config = json.loads(path.read_text())
            if (config.get('target') != 'alliance' or config.get('budget') != 1
                    or config.get('inference_only') or not (path.parent / 'selection.json').is_file()):
                continue
            model = config.get('embedding_model', IMAGE_TRAINERS.get(config.get('model')))
            if args.models and model not in args.models:
                continue
            if args.sources and config['source'] not in args.sources:
                continue
            if args.seeds and config['seed'] not in args.seeds:
                continue
            expected = 'coregistered' if regime == 'coregistered_s2' else 'fixed'
            if config.get('data_variant') != expected:
                raise ValueError(f'{path}: expected {expected} training inputs for {regime}')
            output = args.output_root / path.parent.relative_to(args.results_root)
            experiments.append(Experiment(path.parent, regime, config, output))
    return experiments


def test_rows(benchmark, class_names):
    """Filter test dates without rebuilding the saved model's class vocabulary."""
    frame = pd.read_csv(benchmark, dtype={'SurveyID': str}, low_memory=False)
    dates = pd.to_datetime(frame.SurveyDate, errors='coerce', utc=True, format='mixed')
    frame = frame.loc[frame['split'].isin(TEST_SPLITS) & dates.dt.year.ge(2017)
                      & frame.Alliance.notna(), ['SurveyID', 'split', 'Alliance']].copy()
    if frame.empty:
        raise ValueError(f'{benchmark}: no labeled 2017+ test surveys')
    frame = frame.rename(columns={'SurveyID': 'survey_point_id', 'Alliance': 'label'})
    if frame.survey_point_id.isna().any() or frame.survey_point_id.duplicated().any():
        raise ValueError(f'{benchmark}: test survey IDs must be present and unique')
    frame['label'] = frame.label.astype(str)
    frame['label_index'] = frame.label.map({name: i for i, name in enumerate(class_names)})
    if frame.label_index.isna().any():
        raise ValueError(f'{benchmark}: test labels are absent from saved classes.csv')
    frame['label_index'] = frame.label_index.astype(int)
    return frame.reset_index(drop=True)


def metadata(experiment, args):
    for name in ('config.json', 'classes.csv', 'train_ids.csv', 'selection.json', experiment.artifact.name):
        if not (experiment.run / name).is_file():
            raise FileNotFoundError(f'{experiment.run}: missing {name}; inference requires a saved model (no --csv-only)')
    classes = pd.read_csv(experiment.run / 'classes.csv', dtype={'label': str}, keep_default_na=False)
    if (classes.label_index.tolist() != list(range(len(classes))) or classes.label.duplicated().any()
            or len(classes) != experiment.config['class_count']):
        raise ValueError(f'{experiment.run}: invalid saved class vocabulary')
    train = pd.read_csv(experiment.run / 'train_ids.csv')
    if train.empty or not train.label_index.between(0, len(classes) - 1).all():
        raise ValueError(f'{experiment.run}: invalid saved training class indices')
    benchmark = (args.benchmark or Path(experiment.config['benchmark'])).resolve()
    return classes.label.tolist(), train.label_index.to_numpy(dtype=int), benchmark


def prepare_inputs(experiment, args, class_names, benchmark):
    rows = test_rows(benchmark, class_names)
    config = experiment.config
    if config.get('embedding_model') == 'mosaiks':
        return prepare_mosaiks_inputs(experiment, rows)
    if not experiment.gpu:
        adapters = discover_embedding_configs(HERE / 'probe_embeddings', REPO_ROOT)
        loaded = load_features(adapters[config['embedding_model']], config['source'],
                               experiment.variant, configs=adapters)
        if loaded.columns != config['feature_columns']:
            raise ValueError(f'{experiment.run}: opposite-input feature columns differ from training')
        rows, values = attach_features(rows, loaded.frame, config['feature_columns'],
                                      preserve_types=config.get('feature_preprocessing_required', False))
        paths = list(loaded.component_paths)
        inputs = {'embeddings': str(paths[0]) if len(paths) == 1 else [str(p) for p in paths]}
        return rows, values, inputs, paths
    from imagery_utils import attach_tiles, dataset_band_names, read_tile_manifest, TileDataset
    root = imagery_root(data_variant=experiment.variant).resolve()
    manifest_path = root / 'manifest.csv'
    manifest = read_tile_manifest(manifest_path, config['source'], experiment.variant)
    rows = attach_tiles(rows, manifest, config['source'], root)
    if dataset_band_names(rows, config['source'], config['all_bands']) != tuple(config['input_bands']):
        raise ValueError(f'{experiment.run}: opposite-input bands differ from training')
    dataset = TileDataset(rows, config['source'], config['all_bands'], False,
                          resize_size=232 if config['resize'] else None,
                          band_names=tuple(config['input_bands']))
    if dataset[0][0].shape[0] != config['input_channels']:
        raise ValueError(f'{experiment.run}: opposite-input band count differs from training')
    return rows, None, {'manifest': str(manifest_path), 'tiles_root': str(root)}, [manifest_path]


def mosaiks_generator():
    """Reuse exactly the native crop and random-convolution code used in training."""
    path = REPO_ROOT / 'reproducibility/b_generate_inputs/ii_generate_embeddings/MOSAIKS/generate_embeddings.py'
    spec = importlib.util.spec_from_file_location('cross_input_mosaiks_generator', path)
    module = importlib.util.module_from_spec(spec)
    previous_path = sys.path.copy()
    try:
        spec.loader.exec_module(module)
    finally:
        # The generator prepends its own directory, which also has a launch.py.
        # Keep the prediction launcher's resource helpers resolvable afterward.
        sys.path[:] = previous_path
    return module


def prepare_mosaiks_inputs(experiment, rows):
    """Change imagery dates while keeping the trained random feature basis fixed."""
    from imagery_utils import attach_tiles, read_tile_manifest
    metadata_path = Path(experiment.config['embeddings']).with_suffix('.config.json')
    metadata = json.loads(metadata_path.read_text())
    if (metadata['model'] != 'MOSAIKS' or metadata['spatial_preprocessing'] != 'native_center_crop'
            or metadata['data_variant'] != experiment.config['data_variant']):
        raise ValueError(f'{metadata_path}: incompatible training MOSAIKS metadata')
    filter_path = Path(metadata['filter_checkpoint']).resolve()
    generator = mosaiks_generator()
    filters = generator.load_filter_bank(filter_path)
    if (len(filters) * 2 != len(experiment.config['feature_columns'])
            or len(filters) != metadata['num_filters']):
        raise ValueError(f'{filter_path}: filter count differs from the trained feature count')
    root = imagery_root(data_variant=experiment.variant).resolve()
    manifest_path = root / 'manifest.csv'
    manifest = read_tile_manifest(manifest_path, experiment.config['source'], experiment.variant)
    rows = attach_tiles(rows, manifest, experiment.config['source'], root)
    generator.TileDataset(rows, metadata['image_size'])[0]
    inputs = {'embeddings': None, 'training_embeddings': experiment.config['embeddings'],
              'feature_extraction': 'mosaiks_training_filters_v1',
              'filter_checkpoint': str(filter_path),
              'filter_checkpoint_sha256': hashlib.sha256(filter_path.read_bytes()).hexdigest(),
              'mosaiks_image_size': metadata['image_size'],
              'manifest': str(manifest_path), 'tiles_root': str(root)}
    return rows, None, inputs, [manifest_path, metadata_path, filter_path]


def mosaiks_probabilities(experiment, args, rows, config):
    import joblib
    import numpy as np
    from torch.utils.data import DataLoader
    generator = mosaiks_generator()
    device = generator.eu.resolve_device(args.device)
    filters = generator.load_filter_bank(Path(config['filter_checkpoint'])).to(device)
    dataset = generator.TileDataset(rows, config['mosaiks_image_size'])
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=args.workers,
                        pin_memory=device.type == 'cuda')
    model = joblib.load(experiment.artifact)
    batches = []
    probability_classes = None
    for _, images in loader:
        features = generator.encode_batch(images.to(device), filters, filter_batch_size=256)
        probabilities, probability_classes = class_probabilities(model, features.cpu().numpy())
        batches.append(probabilities)
    return np.concatenate(batches), probability_classes


def file_identity(path):
    stat = path.stat()
    return {'path': str(path), 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def inference_config(experiment, benchmark, inputs, paths):
    return {**experiment.config, **inputs, 'inference_only': True, 'prediction_splits': ['test'],
            'training_run': str(experiment.run), 'training_regime': experiment.regime,
            'training_data_variant': experiment.config['data_variant'],
            'training_benchmark': experiment.config['benchmark'],
            'data_variant': experiment.variant, 'benchmark': str(benchmark),
            'test_min_year': 2017, 'csv_only': True,
            'input_identity': [file_identity(path) for path in
                               [experiment.artifact, experiment.run / 'config.json',
                                experiment.run / 'classes.csv', experiment.run / 'train_ids.csv',
                                benchmark, *paths]]}


def complete(experiment, config):
    if not all((experiment.output / name).is_file() for name in
               ('config.json', 'selection.json', 'classes.csv', 'train_ids.csv', 'test_predictions.csv')):
        return False
    try:
        return json.loads((experiment.output / 'config.json').read_text()) == config
    except (OSError, ValueError):
        return False


def image_trainer(model_name):
    trainer_name = IMAGE_TRAINERS[model_name]
    spec = importlib.util.spec_from_file_location('cross_input_image_trainer',
                                                 HERE / f'baselines/{trainer_name}/train.py')
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    return trainer


def image_probabilities(experiment, args, rows, class_names):
    import torch
    config = experiment.config
    trainer = image_trainer(config['model'])
    device = trainer.resolve_device(args.device)
    checkpoint = torch.load(experiment.artifact, map_location='cpu', weights_only=False)
    if checkpoint['class_names'] != class_names or checkpoint['config'] != config:
        raise ValueError(f'{experiment.run}: checkpoint metadata differs from saved configuration/classes')
    model = trainer.build_model(len(class_names), config['input_channels'], pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    loader_args = argparse.Namespace(**{**config, 'workers': args.workers,
                                       'input_band_names': tuple(config['input_bands'])})
    loader = trainer.make_loader(rows, loader_args, training=False, device=device)
    *_, probabilities = trainer.run_epoch(model, loader, torch.nn.CrossEntropyLoss(), device,
                                          collect_probabilities=True)
    return probabilities, None


def evaluate(experiment, args, prepared):
    class_names, training_labels, rows, values, config = prepared
    if experiment.gpu:
        probabilities, probability_classes = image_probabilities(experiment, args, rows, class_names)
    elif experiment.config.get('embedding_model') == 'mosaiks':
        probabilities, probability_classes = mosaiks_probabilities(experiment, args, rows, config)
    else:
        import joblib
        model = joblib.load(experiment.artifact)
        probabilities, probability_classes = class_probabilities(model, values)
    output = experiment.output
    output.mkdir(parents=True, exist_ok=True)
    (output / 'selection.json').unlink(missing_ok=True)
    save_json(config, output / 'config.json')
    for name in ('classes.csv', 'train_ids.csv'):
        shutil.copyfile(experiment.run / name, output / name)
    save_predictions(rows, probabilities, class_names, output / 'test_predictions.csv',
                     training_labels=training_labels, probability_classes=probability_classes)
    save_json({'training_run': str(experiment.run), 'inference_only': True,
               'test_rows': len(rows)}, output / 'selection.json')
    print(f'Saved {len(rows):,} test predictions: {output}', flush=True)


def worker_command(experiment, args):
    command = [sys.executable, str(HERE / 'cross_input.py'), '--mode', 'run',
               '--results-root', str(args.results_root), '--output-root', str(args.output_root),
               '--run-dir', str(experiment.run), '--workers', str(args.workers), '--device', args.device]
    if args.benchmark:
        command += ['--benchmark', str(args.benchmark)]
    if args.rerun_completed:
        command += ['--rerun-completed']
    return command


def main(argv=None):
    load_dotenv(REPO_ROOT / '.env', override=False)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--output-root', type=Path, default=HERE / 'cross_input_results')
    parser.add_argument('--benchmark', type=Path, help='Override saved benchmarks; original split assignments are preserved')
    parser.add_argument('--mode', choices=('plan', 'check', 'run', 'submit'), default='plan')
    parser.add_argument('--submitit', action='store_true', help='Alias for --mode submit')
    parser.add_argument('--regimes', nargs='+', choices=REGIMES, default=list(REGIMES))
    parser.add_argument('--models', nargs='+', help='Saved embedding model names or ResNet50/ViT-Large')
    parser.add_argument('--sources', nargs='+')
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--run-dir', type=Path, help='Evaluate only this saved run')
    parser.add_argument('--workers', type=int, default=int(os.environ.get('SUBMITIT_CPUS_PER_TASK', 4)))
    parser.add_argument('--device', choices=('cpu', 'cuda', 'auto'), default='auto')
    parser.add_argument('--qos')
    parser.add_argument('--embeddings-dir', type=Path, help='Parent of embeddings_fixed/ and embeddings_coregistered/')
    parser.add_argument('--rerun-completed', action='store_true')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args(argv)
    if args.submitit:
        if args.mode not in ('plan', 'submit'):
            parser.error('--submitit conflicts with --mode')
        args.mode = 'submit'
    if args.workers < 1:
        parser.error('--workers must be positive')
    args.results_root = args.results_root.resolve()
    args.output_root = args.output_root.resolve()
    if args.output_root == args.results_root or args.output_root in args.results_root.parents:
        parser.error('--output-root must not contain the training results root')
    if args.benchmark:
        args.benchmark = args.benchmark.resolve()
    if args.embeddings_dir:
        os.environ['VEGBENCH_EMBEDDINGS_DIR'] = str(args.embeddings_dir.resolve())
    # A shared override could silently feed the same tiles to both variants.
    experiments = discover_experiments(args)
    if args.run_dir:
        experiments = [e for e in experiments if e.run == args.run_dir.resolve()]
    if not experiments:
        parser.error('No completed full-budget alliance runs match the selection')
    if any(e.requires_gpu for e in experiments) and os.environ.get('VEGBENCH_IMAGERY_DIR'):
        parser.error('Remove VEGBENCH_IMAGERY_DIR so opposite variants use separate imagery directories')
    print(f'{len(experiments)} cross-input experiments', flush=True)
    if args.mode == 'plan':
        for key, count in Counter((e.regime, e.variant) for e in experiments).items():
            print(f'{key[0]} -> {key[1]}: {count} runs', flush=True)
        if args.verbose:
            for experiment in experiments:
                print(shlex.join(worker_command(experiment, args)), flush=True)
        return 0
    pending = []
    failed = False
    checked_inputs = {}
    print('Checking inputs before inference or submission; OK lines are input checks, not job IDs.', flush=True)
    # Audit every selected run before starting local inference or submitting jobs.
    for index, experiment in enumerate(experiments, start=1):
        try:
            class_names, training_labels, benchmark = metadata(experiment, args)
            key = json.dumps([str(benchmark), class_names, experiment.variant,
                              {key: experiment.config.get(key) for key in
                               ('model', 'embedding_model', 'embeddings', 'source', 'feature_columns',
                                'feature_preprocessing_required', 'all_bands', 'resize',
                                'input_bands', 'input_channels')}], sort_keys=True)
            if key not in checked_inputs:
                print(f'CHECK [{index}/{len(experiments)}] loading {experiment.run} '
                      f'with {experiment.variant} inputs', flush=True)
                rows, values, inputs, paths = prepare_inputs(experiment, args, class_names, benchmark)
                checked_inputs[key] = inputs, paths
                del rows, values
            inputs, paths = checked_inputs[key]
            config = inference_config(experiment, benchmark, inputs, paths)
            if args.rerun_completed or not complete(experiment, config):
                pending.append(experiment)
            print(f'OK [{index}/{len(experiments)}] {experiment.run}', flush=True)
        except (OSError, ValueError, KeyError) as error:
            print(f'FAIL {experiment.run}: {error}', flush=True)
            failed = True
    if failed:
        parser.exit(1, 'Input checks failed; no inference jobs started.\n')
    print(f'{len(pending)} pending experiments', flush=True)
    if args.mode == 'check':
        return 0
    if args.mode == 'run':
        for experiment in pending:
            class_names, training_labels, benchmark = metadata(experiment, args)
            rows, values, inputs, paths = prepare_inputs(experiment, args, class_names, benchmark)
            config = inference_config(experiment, benchmark, inputs, paths)
            evaluate(experiment, args, (class_names, training_labels, rows, values, config))
    else:
        import cloudpickle
        import submitit
        import slurm_utils
        from launch import resources
        cloudpickle.register_pickle_by_value(slurm_utils)
        cluster = 'debug' if os.environ.get('SUBMITIT_DEBUG', '').lower() in {'1', 'true', 'yes'} else 'slurm'
        print(f'Input checks passed. Submitting {len(pending)} inference jobs using {cluster}.', flush=True)
        for gpu in (False, True):
            group = [e for e in pending if e.requires_gpu == gpu]
            if not group:
                continue
            executor = submitit.AutoExecutor(folder=args.output_root / 'submitit/%j', cluster=cluster,
                slurm_max_num_timeout=int(os.environ.get('SUBMITIT_MAX_NUM_TIMEOUT', 20)))
            parameters = resources(args, gpu)
            parameters['name'] = 'vegbench-cross-input'
            executor.update_parameters(**parameters)
            overrides = [f'{key}={value}' for key, value in os.environ.items() if key.startswith('VEGBENCH_')]
            print(f'Submitting {len(group)} {"tile-input" if gpu else "saved-feature"} jobs...', flush=True)
            with executor.batch():
                jobs = [executor.submit(slurm_utils.ResumableCommand(
                    ['env', '-u', 'VIRTUAL_ENV', *overrides, *worker_command(e, args)], cwd=REPO_ROOT)) for e in group]
            print(f'Submitted {len(jobs)} {"tile-input" if gpu else "saved-feature"} jobs.', flush=True)
            for experiment, job in zip(group, jobs):
                print(f'{experiment.run}: job {job.job_id}', flush=True)
                if cluster == 'debug':
                    job.result()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
