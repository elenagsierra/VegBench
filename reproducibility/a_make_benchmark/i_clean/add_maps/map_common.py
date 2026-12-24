"""Shared CSV helpers and map paths. Metadata facts are reviewed in map_info.csv."""
from __future__ import annotations

import csv
from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import tempfile

HERE = Path(__file__).resolve().parent
CLEAN = HERE.parent
DEFAULT_SURVEYS = CLEAN / 'surveys/cleaned_ds1020.csv'
DEFAULT_REFERENCE = CLEAN / 'reference.csv'
DEFAULT_CATALOG = HERE / 'map_catalog.csv'
DEFAULT_MAP_INFO = HERE / 'map_info.csv'
PROJECT_FIELDS = ('ProjectCode', 'ProjCode', 'mapping_project_code')
YEAR_FIELDS = ('Ortho_NAIP_Year', 'Ortho_Base_Year', 'Year_photo')
CATALOG_COLUMNS = ('dataset_id', 'title', 'url', 'gdb_path', 'layer',
                   'metadata_path', 'status', 'detail')


def value_text(value):
    if value is None:
        return ''
    text = str(value).strip()
    return '' if text.casefold() in {'', '<null>', 'null', 'none', 'nan', 'n/a', 'na', 'nat'} else text


def field_key(name):
    return re.sub(r'[^a-z0-9]', '', str(name).casefold())


def projects(value):
    return {part.strip().casefold() for part in re.split(r'[,;|]', value_text(value))
            if value_text(part)}


def years(value):
    return {int(year) for year in re.findall(r'(?<!\d)(?:19|20)\d{2}(?!\d)', value_text(value))}


def first_years(row):
    normalized = {field_key(k): v for k, v in row.items()}
    for name in YEAR_FIELDS:
        if found := years(normalized.get(field_key(name))):
            return found
    return set()


def feature_projects(row):
    normalized = {field_key(k): v for k, v in row.items()}
    result = set()
    for name in PROJECT_FIELDS:
        result.update(projects(normalized.get(field_key(name))))
    return result


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


@contextmanager
def csv_output(path, columns):
    """Stream CSV rows into an atomic replacement, without retaining them."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', newline='', encoding='utf-8',
                                         dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            yield writer
        os.chmod(temporary, 0o644)
        temporary.replace(path)
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)


def write_csv(path, columns, rows):
    """Replace a CSV only after every row has been written successfully."""
    with csv_output(path, columns) as writer:
        writer.writerows(rows)


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


@dataclass
class Source:
    dataset: str
    path: Path
    layer: str
    projects: set[str] = field(default_factory=set)
    years: set[int] = field(default_factory=set)

def load_sources(catalog, map_info=DEFAULT_MAP_INFO):
    """Read local layers and optional reviewed facts; do not parse HTML or scan GDBs."""
    catalog = Path(catalog).resolve()
    columns, rows = read_csv(catalog)
    if missing := {'dataset_id', 'gdb_path', 'layer'} - set(columns):
        raise ValueError(f'Map catalog lacks columns: {sorted(missing)}')
    _, info_rows = read_csv(map_info)
    reviewed = {row['dataset_id']: row for row in info_rows}
    sources, problems = {}, []
    for row in rows:
        if row.get('status') == 'secondary_layer':
            continue
        if row.get('status', 'ok') not in {'ok', 'metadata_incomplete'}:
            problems.append(f"{row['dataset_id']}: {row.get('status')}: {row.get('detail', '')}")
            continue
        try:
            path = Path(row['gdb_path'])
            if not row['gdb_path'] or not row['layer']:
                raise ValueError('gdb_path and layer must be nonempty')
            if not path.is_absolute():
                path = catalog.parent / path
            path = path.resolve()
            key = (str(path), row['layer'])
            if key not in sources:
                facts = reviewed.get(row['dataset_id'], {})
                sources[key] = Source(row['dataset_id'], path, row['layer'],
                                      projects(facts.get('project_code')), years(facts.get('map_year')))
        except Exception as error:
            problems.append(f"{row['dataset_id']}: {error}")
    return list(sources.values()), problems
