"""Encode downloaded four-observation HLS sequences with Prithvi V2 600M-TL."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import uuid
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from filelock import FileLock
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import embedding_utils as eu
import rasterio
from data_variants import imagery_root, embeddings_root
from spatial_utils import center_crop
MODEL_REVISION = "3d72adc6dfc4cc3862bf4f41da8c83db267193c9"
from Prithvi_V2 import load_hls_prithvi_model, PRITHVI_EMBEDDING_SIZE, PRITHVI_MEAN, PRITHVI_STD, PRITHVI_IMAGE_SIZE

FEATURES = [f'embedding_{i:04d}' for i in range(PRITHVI_EMBEDDING_SIZE)]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tiles-root', type=Path, default=imagery_root(REPO_ROOT))
    p.add_argument('--data-variant', choices=['fixed', 'coregistered'], default='fixed')
    p.add_argument('--manifest', type=Path, help='Override the downloader manifest.csv.')
    p.add_argument('--output-dir', type=Path, help='Exact output directory (includes shards and embeddings.parquet).')
    p.add_argument('--checkpoint', type=Path, default=eu.resolve_model_weight_dir(REPO_ROOT) / 'PrithviV2/Prithvi_EO_V2_600M_TL.pt')
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--workers', type=int, default=4, help='CPU raster-loading workers; model uses one device.')
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--precision', choices=['fp32', 'bf16', 'fp16'], default='fp32')
    p.add_argument('--limit', type=int)
    p.add_argument('--overwrite', action='store_true', help='Discard this output directory’s cached embeddings.')
    p.add_argument('--dry-run', action='store_true', help='Validate selected inputs without loading model weights or writing outputs.')
    args = p.parse_args(argv)
    if args.batch_size < 1 or args.workers < 0 or (args.limit is not None and args.limit < 1):
        p.error('batch-size/limit must be positive; workers must be nonnegative')
    args.manifest = args.manifest or args.tiles_root / 'manifest.csv'
    args.output_dir = args.output_dir or embeddings_root(REPO_ROOT, args.data_variant) / 'PrithviV2/hls'
    return args


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def selected_rows(args):
    rows = eu.load_manifest(args.manifest, 'hls', args.tiles_root,
                            data_variant=args.data_variant,
                            metadata_columns=('latitude', 'longitude', 'acquisition_dates', 'bands'))
    if args.limit:
        rows = rows.head(args.limit).copy()
    rows['sequence_path'] = rows.tile.map(lambda path: str((args.tiles_root / path).resolve()))
    # Tile filenames include the downloader's version, grid and requested date.
    # Include acquisition metadata and TL coordinates in the embedding cache key.
    rows['input_hash'] = [hashlib.sha256(json.dumps([
        row.sequence_path, row.acquisition_dates, row.bands, row.latitude, row.longitude
    ]).encode()).hexdigest() for row in rows.itertuples()]
    return rows


def load_sequence_inputs(row, *, crop_size=224):
    """Read the downloader's time-major 24-band TIFF as six-band C,T,H,W."""
    bands = [f't{time}_{band}' for time in range(1, 5)
             for band in ('blue', 'green', 'red', 'nir', 'swir1', 'swir2')]
    if json.loads(row['bands']) != bands:
        raise ValueError('Expected four HLS observations in blue/green/red/NIR/SWIR order')
    dates = pd.to_datetime(json.loads(row['acquisition_dates']), utc=True)
    if len(dates) != 4 or not dates.is_monotonic_increasing or dates.has_duplicates:
        raise ValueError('Expected four distinct chronological acquisition dates')
    with rasterio.open(row['sequence_path']) as source:
        if source.count != 24 or not np.allclose(source.res, (30, 30)):
            raise ValueError('Expected 24 HLS bands on a 30 m grid')
        image = center_crop(source.read(out_dtype='float32', masked=True), crop_size)
    image = np.ma.filled(image, np.nan).reshape(4, 6, crop_size, crop_size).transpose(1, 0, 2, 3)
    mean = np.asarray(PRITHVI_MEAN, np.float32)[:, None, None, None]
    std = np.asarray(PRITHVI_STD, np.float32)[:, None, None, None]
    # Convert exported reflectance to the released DN normalization units.
    # Cloud-masked and missing pixels become zero after normalization.
    image = np.where(np.isfinite(image) & (image != -9999), image * 10000, mean)
    return dict(imagery=np.ascontiguousarray((image - mean) / std),
                temporal_coords=np.asarray([[d.year, d.dayofyear] for d in dates], np.float32),
                location_coords=np.asarray([row['latitude'], row['longitude']], np.float32))


class HLSSequenceDataset(Dataset):
    def __init__(self, rows, crop_size=224):
        self.rows, self.crop_size = rows, crop_size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        try:
            inputs = load_sequence_inputs(row, crop_size=self.crop_size)
            time, location = inputs['temporal_coords'], inputs['location_coords']
            if time.shape != (4, 2) or location.shape != (2,) or not all(np.isfinite(x).all() for x in inputs.values()):
                raise ValueError('Invalid imagery or TL coordinate shapes/values')
            dates = pd.to_datetime(json.loads(row['acquisition_dates']), utc=True)
            expected = np.array([[d.year, d.dayofyear] for d in dates], dtype=np.float32)
            if not np.array_equal(time, expected) or not (-90 <= location[0] <= 90 and -180 <= location[1] <= 180):
                raise ValueError('Temporal coordinates disagree with acquisitions, or invalid lat/lon')
            return index, inputs, None
        except Exception as exc:
            return index, None, str(exc)


def collate_samples(samples):
    return samples


def atomic_parquet(frame, path):
    tmp = path.with_suffix('.tmp.parquet')
    frame.to_parquet(tmp, index=False)
    tmp.replace(path)


def cached_embeddings(directory):
    paths = sorted(p for p in (directory / 'shards').glob('*.parquet') if not p.name.endswith('.tmp.parquet'))
    if not paths:
        return pd.DataFrame(columns=['survey_point_id', 'input_hash', 'embedding'])
    frame = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    if frame.duplicated(['survey_point_id', 'input_hash']).any():
        raise ValueError('Duplicate cached embeddings; use a separate output directory')
    return frame


def run(args):
    rows = selected_rows(args)
    errors = []
    print(f'Selected {len(rows):,} completed HLS sequences', flush=True)
    if args.dry_run:
        pending = rows
    else:
        config = dict(version=4, model='Prithvi-EO-2.0-600M-TL', model_revision=MODEL_REVISION,
                      checkpoint_sha256=sha256_file(args.checkpoint), crop_size=PRITHVI_IMAGE_SIZE,
                      num_frames=4, pooling='mean_final_layer_excluding_cls_over_space_and_time',
                      normalization='released_v2_dn_from_reflectance', temporal_coords='year,day_of_year',
                      location_coords='latitude,longitude', precision=args.precision,
                      torch_version=torch.__version__, terratorch_version=version('terratorch'))
        config_path = args.output_dir / 'run_config.json'
        if config_path.exists() and not args.overwrite and json.loads(config_path.read_text()) != config:
            raise ValueError('Output configuration changed; choose another --output-dir or --overwrite')
        if not config_path.exists() and list((args.output_dir / 'shards').glob('*.parquet')) and not args.overwrite:
            raise ValueError('Cached shards lack run_config.json')
        if args.overwrite:
            for path in (args.output_dir / 'shards').glob('*.parquet'):
                path.unlink()
            (args.output_dir / 'embeddings.parquet').unlink(missing_ok=True)
        tmp = config_path.with_suffix('.tmp.json')
        tmp.write_text(json.dumps(config, indent=2) + '\n')
        tmp.replace(config_path)
        cache = cached_embeddings(args.output_dir)
        keys = set(zip(cache.survey_point_id, cache.input_hash))
        pending = rows.loc[[key not in keys for key in zip(rows.survey_point_id, rows.input_hash)]].reset_index(drop=True) if len(rows) else rows
        print(f'Reusing {len(rows) - len(pending):,}; pending {len(pending):,}', flush=True)
    dataset = HLSSequenceDataset(pending.to_dict('records'), PRITHVI_IMAGE_SIZE)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate_samples)
    model = None
    if len(pending) and not args.dry_run:
        device = eu.resolve_device(args.device)
        if args.precision != 'fp32' and device.type != 'cuda':
            raise ValueError('bf16/fp16 require CUDA; use fp32 on CPU')
        if args.precision == 'bf16' and not torch.cuda.is_bf16_supported():
            raise ValueError('This GPU does not support bf16')
        print(f'Loading four-frame 600M-TL on {device}; precision={args.precision}', flush=True)
        model = load_hls_prithvi_model(args.checkpoint, device, image_size=PRITHVI_IMAGE_SIZE)
    for samples in tqdm(loader, desc='Validating HLS' if args.dry_run else 'Embedding HLS'):
        good = []
        for index, inputs, error in samples:
            if error:
                errors.append({'survey_point_id': dataset.rows[index]['survey_point_id'], 'error': error})
            else:
                good.append((index, inputs))
        if not good or args.dry_run:
            continue
        inputs = {key: torch.from_numpy(np.stack([item[key] for _, item in good])).to(device) for key in good[0][1]}
        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=args.precision != 'fp32',
                                                   dtype=torch.bfloat16 if args.precision == 'bf16' else torch.float16):
            embeddings = model(**inputs).float().cpu().numpy()
        if not np.isfinite(embeddings).all():
            raise ValueError('Model produced nonfinite embeddings; try fp32')
        # Pack vectors inside cache shards to avoid 1,280-column Parquet metadata
        # overhead for every small GPU batch. The final table uses wide features.
        batch = pd.DataFrame({'embedding': list(embeddings)})
        batch.insert(0, 'input_hash', [dataset.rows[i]['input_hash'] for i, _ in good])
        batch.insert(0, 'survey_point_id', [dataset.rows[i]['survey_point_id'] for i, _ in good])
        shard = args.output_dir / 'shards' / f'{uuid.uuid4().hex}.parquet'
        shard.parent.mkdir(parents=True, exist_ok=True)
        atomic_parquet(batch, shard)
    if args.dry_run:
        failed_inputs = len(errors)
        print(f'Validated {len(rows) - failed_inputs:,} sequences; {len(errors)} errors')
        for error in errors[:10]:
            print(error)
        if errors:
            raise RuntimeError('HLS validation failed for one or more sequences')
        return
    pd.DataFrame(errors, columns=['survey_point_id', 'error']).to_csv(args.output_dir / 'errors.csv', index=False)
    cache = cached_embeddings(args.output_dir)
    output = rows.merge(cache, on=['survey_point_id', 'input_hash'], how='inner', validate='one_to_one') if len(rows) else cache.iloc[:0]
    vectors = np.stack(output.pop('embedding')) if len(output) else np.empty((0, PRITHVI_EMBEDDING_SIZE), np.float32)
    output = pd.concat([output.reset_index(drop=True), pd.DataFrame(vectors, columns=FEATURES)], axis=1)
    atomic_parquet(output, args.output_dir / 'embeddings.parquet')
    print(f'Wrote {len(output):,} embeddings to {args.output_dir / "embeddings.parquet"}; {len(errors)} errors (see errors.csv)', flush=True)
    if errors:
        raise RuntimeError('Some sequences failed; successful embeddings are saved. Rerun to retry failures.')


def main(argv=None):
    args = parse_args(argv)
    if args.dry_run:
        run(args)
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with FileLock(str(args.output_dir / '.generation.lock'), timeout=0):
            run(args)


if __name__ == '__main__':
    main()
