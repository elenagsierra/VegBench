#!/usr/bin/env python3
"""Download map_links.csv archives and inventory their polygon geodatabases.

    uv run download_maps.py
    uv run download_maps.py --dataset-id ds169 --maps-dir /tmp/vegbench-maps
"""
from __future__ import annotations

import argparse
from http.client import HTTPException
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import ssl
import stat
import tempfile
import time
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from zipfile import ZipFile

from map_common import CATALOG_COLUMNS, DEFAULT_CATALOG, HERE, read_csv, write_csv


def download(url, destination, *, retries=3, timeout=60):
    """Stream to a temporary file; retries never append to partial content."""
    import certifi

    destination = Path(destination)
    temporary = destination.with_suffix(destination.suffix + '.part')
    for attempt in range(retries):
        try:
            request = Request(url, headers={'User-Agent': 'VegBench-map-downloader/1.0'})
            with urlopen(request, timeout=timeout,
                         context=ssl.create_default_context(cafile=certifi.where())) as response:
                with temporary.open('wb') as output:
                    shutil.copyfileobj(response, output, length=1024 * 1024)
                expected = response.headers.get('Content-Length')
                if expected is not None and temporary.stat().st_size != int(expected):
                    raise OSError('Incomplete download: Content-Length mismatch')
            temporary.replace(destination)
            return
        except (OSError, ValueError, HTTPException):
            temporary.unlink(missing_ok=True)
            if attempt + 1 == retries:
                raise
            time.sleep(min(2 ** attempt, 8))


def extract_archive(archive, destination):
    """Reject unsafe ZIP members before extracting any file."""
    destination = Path(destination)
    with ZipFile(archive) as zipped:
        for member in zipped.infolist():
            path = PurePosixPath(member.filename.replace('\\', '/'))
            if (path.is_absolute() or '..' in path.parts
                    or (path.parts and ':' in path.parts[0])
                    or stat.S_ISLNK(member.external_attr >> 16)):
                raise ValueError(f'Unsafe ZIP member: {member.filename}')
            if '\\' in member.filename:
                raise ValueError(f'Unsupported ZIP separator: {member.filename}')
        zipped.extractall(destination)


def geodatabases(directory):
    return sorted(path for path in Path(directory).rglob('*')
                  if path.is_dir() and path.suffix.casefold() == '.gdb')


def fetch_dataset(row, maps_dir, *, overwrite=False, retries=3, timeout=60,
                  fetch=download, metadata_download=True):
    """Publish an extracted directory only after a valid GDB archive is present."""
    url = row['url'].strip()
    dataset = Path(urlparse(url).path).stem.lower()
    if not re.fullmatch(r'ds\d+', dataset):
        raise ValueError(f'Expected a dsNNNN.zip URL, got {url!r}')
    maps_dir = Path(maps_dir)
    maps_dir.mkdir(parents=True, exist_ok=True)
    target = maps_dir / dataset
    marker = target / '.complete.json'
    if not overwrite and marker.exists():
        try:
            saved = json.loads(marker.read_text())
        except (OSError, ValueError):
            saved = {}
        if saved.get('url') == url and geodatabases(target):
            return dataset, target
    with tempfile.TemporaryDirectory(prefix=f'.{dataset}-', dir=maps_dir) as temporary:
        temporary = Path(temporary)
        archive, extracted = temporary / 'download.zip', temporary / 'extracted'
        fetch(url, archive, retries=retries, timeout=timeout)
        extract_archive(archive, extracted)
        if not geodatabases(extracted):
            raise ValueError('Archive contains no .gdb directory')
        warning = ''
        if metadata_download and urlparse(url).hostname == 'filelib.wildlife.ca.gov':
            metadata_url = ('https://filelib.wildlife.ca.gov/Public/BDB/GIS/BIOS/'
                            f'metadata/DS{int(dataset[2:]):04d}.html')
            try:
                fetch(metadata_url, extracted / 'bios_metadata.html', retries=retries, timeout=timeout)
            except (OSError, ValueError, HTTPException) as error:
                warning = f'Metadata download failed: {error}'
        (extracted / '.complete.json').write_text(json.dumps({'url': url, 'warning': warning}))
        previous = temporary / 'previous'
        if target.exists():
            target.replace(previous)
        try:
            extracted.replace(target)
        except OSError:
            if previous.exists():
                previous.replace(target)
            raise
    return dataset, target


def inventory(dataset, directory, row, catalog):
    import pyogrio

    metadata = sorted(path for path in Path(directory).rglob('*')
                      if path.is_file() and path.suffix.lower() in {'.xml', '.html', '.htm'})
    base = dict.fromkeys(CATALOG_COLUMNS, '')
    base.update(dataset_id=dataset, title=row.get('title', ''), url=row['url'].strip(),
                metadata_path=';'.join(os.path.relpath(p, Path(catalog).parent) for p in metadata))
    records = []
    for gdb in geodatabases(directory):
        layers = [str(name) for name, kind in pyogrio.list_layers(gdb)
                  if kind and 'Polygon' in kind]
        preferred = [name for name in layers if name.casefold() == dataset]
        selected = preferred or (layers if len(layers) == 1 else [])
        if not layers:
            records.append(dict(base, gdb_path=os.path.relpath(gdb, Path(catalog).parent),
                                status='no_polygon_layer', detail='No polygon feature class found'))
        for layer in layers:
            record = dict(base, gdb_path=os.path.relpath(gdb, Path(catalog).parent), layer=layer)
            if layer not in selected:
                record.update(status='ambiguous_layer' if not selected else 'secondary_layer',
                              detail=f'Available polygon layers: {layers}; choose layer in catalog if needed')
                records.append(record)
                continue
            marker = json.loads((Path(directory) / '.complete.json').read_text())
            record.update(status='ok', detail=marker.get('warning', ''))
            records.append(record)
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--links', type=Path, default=HERE / 'map_links.csv')
    parser.add_argument('--maps-dir', type=Path, default=HERE / 'maps')
    parser.add_argument('--catalog', type=Path, default=DEFAULT_CATALOG)
    parser.add_argument('--inventory-only', action='store_true',
                        help='Rebuild the catalog from downloaded maps without network requests')
    parser.add_argument('--dataset-id', nargs='+', help='Optional dsNNNN subset for smoke tests')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--retries', type=int, default=3)
    parser.add_argument('--timeout', type=float, default=60)
    args = parser.parse_args(argv)
    if args.retries < 1 or args.timeout <= 0:
        parser.error('--retries and --timeout must be positive')
    columns, rows = read_csv(args.links)
    if not {'url'} <= set(columns):
        parser.error('Links CSV must contain url')
    if not rows:
        parser.error('Links CSV contains no maps')
    if args.dataset_id:
        wanted = {v.lower() for v in args.dataset_id}
        rows = [r for r in rows if Path(urlparse(r['url'].strip()).path).stem.lower() in wanted]
        found = {Path(urlparse(r['url'].strip()).path).stem.lower() for r in rows}
        if wanted - found:
            parser.error(f'Dataset IDs absent from links: {sorted(wanted - found)}')
    if args.catalog.resolve() == args.links.resolve():
        parser.error('--catalog must not overwrite an input CSV')
    old_rows = read_csv(args.catalog)[1] if args.catalog.exists() else []
    records = [{column: row.get(column, '') for column in CATALOG_COLUMNS} for row in old_rows]
    failures = 0
    seen = set()
    for n, row in enumerate(rows, 1):
        url = row['url'].strip()
        if url in seen:
            continue
        seen.add(url)
        dataset = Path(urlparse(url).path).stem.lower()
        records = [record for record in records if record['dataset_id'].lower() != dataset]
        try:
            if args.inventory_only:
                directory = args.maps_dir / dataset
                if not geodatabases(directory):
                    raise ValueError('No downloaded geodatabase; run without --inventory-only to fetch it')
            else:
                dataset, directory = fetch_dataset(row, args.maps_dir, overwrite=args.overwrite,
                                                    retries=args.retries, timeout=args.timeout)
            result = inventory(dataset, directory, row, args.catalog.resolve())
            records.extend(result)
            failures += int(any(r['status'] in {'ambiguous_layer', 'no_polygon_layer'} for r in result))
            print(f'{n}/{len(rows)} {dataset}: {len(result)} layer(s)', flush=True)
        except Exception as error:
            failures += 1
            record = dict.fromkeys(CATALOG_COLUMNS, '')
            record.update(dataset_id=Path(urlparse(url).path).stem, title=row.get('title', ''),
                          url=url, status='failed', detail=str(error))
            records.append(record)
            print(f'{n}/{len(rows)} {url}: FAILED: {error}', flush=True)
        # Keep a recoverable inventory even if interrupted during a later map.
        write_csv(args.catalog, CATALOG_COLUMNS, records)
    print(f'Wrote {args.catalog}; {failures} dataset(s) need attention')
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
