"""Run the retained embedding models on fixed or coregistered inputs."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
MODELS = ('DINOv3', 'DINOv3_Sat', 'CRISP', 'Deepbiosphere', 'MOSAIKS',
          'ProM3E', 'SatCLIP', 'AlphaEarth', 'Clay', 'TESSERA_V1',
          'OlmoEarth_V1_3', 'PrithviV2', 'Baselines')
GPU_MODELS = {'DINOv3', 'DINOv3_Sat', 'CRISP', 'Deepbiosphere', 'MOSAIKS',
              'ProM3E', 'SatCLIP', 'PrithviV2'}


def commands(args):
    """Keep each model's existing generator as its entry point."""
    for model in args.models:
        if model == 'Baselines':
            scripts = [('Baselines/extract_features.py', ['--feature-set', name])
                       for name in ('lat_lon', 'copernicus_glo30', 'polaris', 'werk_lidar')]
            scripts += [('Baselines/extract_center_pixel.py', ['--source', source])
                        for source in ('naip', 'landsat', 'sentinel')]
        elif model == 'MOSAIKS':
            scripts = [('MOSAIKS/generate_embeddings.py', [])]
            if args.mode == 'fixed':
                scripts.insert(0, ('MOSAIKS/build_filter_bank.py', []))
        else:
            scripts = [(f'{model}/generate_embeddings.py', [])]
        for script, flags in scripts:
            path = HERE / script
            command = [sys.executable, str(path)]
            command += ['--data-variant', args.mode, *flags]
            if model == 'AlphaEarth':
                command += ['--project', args.project]
            if model in GPU_MODELS and not script.endswith('build_filter_bank.py'):
                device = args.device
                if args.submitit and device == 'auto':
                    device = 'cuda' if int(os.environ.get('SUBMITIT_SLURM_GPUS', 1)) else 'cpu'
                command += ['--device', device]
            if args.overwrite:
                command += ['--overwrite']
            yield model, command


def run_commands(commands, environment, cwd):
    """Run a model's preparation and extraction in the same allocated job."""
    child_environment = os.environ.copy()
    child_environment.update(environment)
    child_environment.pop('VIRTUAL_ENV', None)
    for command in commands:
        subprocess.run(command, cwd=cwd, env=child_environment, check=True)


def executor_parameters(model, device):
    parameters = {
        'name': f'vegbench-{model.lower()}',
        'timeout_min': int(os.environ.get('SUBMITIT_TIMEOUT_MIN', 300)),
        'mem_gb': float(os.environ.get('SUBMITIT_SLURM_MEM', '24GB').upper().removesuffix('GB').removesuffix('G')),
        'cpus_per_task': int(os.environ.get('SUBMITIT_CPUS_PER_TASK', 4)),
        'gpus_per_node': int(os.environ.get('SUBMITIT_SLURM_GPUS', 1)) if model in GPU_MODELS and device != 'cpu' else 0,
        'slurm_srun_args': ['--cpu-bind=none'],
    }
    for suffix, option in [('ACCOUNT', 'account'), ('PARTITION', 'partition'),
                           ('QOS', 'qos'), ('CONSTRAINT', 'constraint')]:
        value = os.environ.get(f'SUBMITIT_SLURM_{suffix}')
        if value:
            parameters[f'slurm_{option}'] = value
    if os.environ.get('SUBMITIT_SLURM_REQUEUE', '').lower() in {'true', '1', 'yes'}:
        parameters['slurm_additional_parameters'] = {'requeue': True}
    if parameters['timeout_min'] < 1 or parameters['mem_gb'] <= 0 or parameters['cpus_per_task'] < 1 or parameters['gpus_per_node'] < 0:
        raise ValueError('Submitit time, memory and CPU requests must be positive; GPUs nonnegative')
    return parameters


def submitit_task(commands, environment):
    from submitit.helpers import CommandFunction, FunctionSequence

    task = FunctionSequence()
    for command in commands:
        task.add(CommandFunction(command, cwd=REPO, env=dict(environment)))
    return task


def main(argv=None):
    load_dotenv(REPO / '.env', override=False)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('fixed', 'coregistered'), required=True)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--project', help='Earth Engine project; required when selecting AlphaEarth')
    parser.add_argument('--benchmark', type=Path, help='Defaults to ii_split/benchmark.csv')
    parser.add_argument('--imagery-dir', type=Path,
                        help='Directory containing manifest.csv and tiles/; defaults to '
                             'VEGBENCH_IMAGERY_DIR or i_download_imagery/imagery_<mode>/')
    parser.add_argument('--output-dir', type=Path, default=HERE,
                        help='Parent of embeddings_fixed/ and embeddings_coregistered/')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--submitit', action='store_true', help='Submit one job per model using .env resources')
    parser.add_argument('--cluster', choices=('slurm', 'local', 'debug'), help='Submitit backend; defaults to Slurm, or debug when SUBMITIT_DEBUG=1')
    parser.add_argument('--log-folder', type=Path, help='Defaults to <output>/embeddings_<mode>/submitit')
    args = parser.parse_args(argv)
    if 'AlphaEarth' in args.models and (not args.project or not args.project.strip()):
        parser.error('--project is required when selecting AlphaEarth')
    if args.cluster and not args.submitit:
        parser.error('--cluster requires --submitit')
    # Pass .env values to workers; existing shell variables retain precedence.
    environment = os.environ.copy()
    environment.pop('VIRTUAL_ENV', None)
    environment['VEGBENCH_EMBEDDINGS_DIR'] = str(args.output_dir.resolve())
    if args.benchmark:
        environment['VEGBENCH_SURVEYS_CSV'] = str(args.benchmark.resolve())
    imagery_dir = args.imagery_dir or Path(os.environ.get('VEGBENCH_IMAGERY_DIR', str(
        REPO / 'reproducibility/b_generate_inputs/i_download_imagery' / f'imagery_{args.mode}')))
    environment['VEGBENCH_IMAGERY_DIR'] = str(imagery_dir.resolve())
    grouped = {}
    for model, command in commands(args):
        grouped.setdefault(model, []).append(command)
    failed = []
    for model, model_commands in grouped.items():
        for command in model_commands:
            print(shlex.join(command), flush=True)
        if args.submitit:
            parameters = executor_parameters(model, args.device)
            cluster = args.cluster or ('debug' if os.environ.get('SUBMITIT_DEBUG', '').lower() in {'1', 'true', 'yes'} else 'slurm')
            logs = (args.log_folder or args.output_dir / f'embeddings_{args.mode}/submitit') / model
            print(f'{model}: {cluster}; resources={parameters}; logs={logs}', flush=True)
            if args.dry_run:
                continue
            import submitit
            executor = submitit.AutoExecutor(folder=logs, cluster=cluster)
            executor.update_parameters(**parameters)
            job = executor.submit(submitit_task(model_commands, environment))
            print(f'{model}: submitted job {job.job_id}', flush=True)
            if cluster == 'debug':
                job.result()
        elif not args.dry_run:
            try:
                run_commands(model_commands, environment, REPO)
            except subprocess.CalledProcessError:
                failed.append(model)
    if failed:
        print(f'Failed tasks: {", ".join(failed)}', flush=True)
    return int(bool(failed))


if __name__ == '__main__':
    raise SystemExit(main())
