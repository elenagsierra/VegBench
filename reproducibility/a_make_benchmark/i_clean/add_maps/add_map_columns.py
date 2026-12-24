#!/usr/bin/env python3
"""Find survey polygons, clean their alliances, and measure purity within each map."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
import math
from pathlib import Path
import re

import pyogrio
from pyogrio.raw import read
from pyproj import Transformer
from shapely import Point, STRtree, box, from_wkb, make_valid, transform, union_all
from shapely.errors import GEOSException

from map_common import (DEFAULT_CATALOG, DEFAULT_MAP_INFO, DEFAULT_REFERENCE,
                        DEFAULT_SURVEYS, PROJECT_FIELDS, YEAR_FIELDS, feature_projects,
                        field_key, first_years, json_text, load_sources, projects,
                        read_csv, write_csv, years)
from map_labels import LabelCleaner, label_field

TILE_SIZE = 5000
SIDES = (135, 2240)
AREA_TOLERANCE = 1e-6
RESULT_COLUMNS = ('map_dataset_id', 'map_layer', 'map_polygon_id',
                  'map_alliance', 'map_label_field', 'map_label_raw', 'map_label_rule',
                  'map_label_conflicts', 'map_project_code', 'map_year', 'map_project_rule',
                  'map_purity_135m', 'map_purity_135m_reason',
                  'map_purity_2240m', 'map_purity_2240m_reason', 'map_status')
MAP_COLUMNS = (*RESULT_COLUMNS, 'map_time_rule', 'map_candidate_count')
AUDIT_COLUMNS = ('map_label_field', 'map_label_raw', 'map_label_rule', 'map_label_conflicts',
                 'map_project_code', 'map_year', 'map_project_rule',
                 'map_purity_135m_reason', 'map_purity_2240m_reason',
                 'map_status', 'map_time_rule', 'map_candidate_count')
CANDIDATE_COLUMNS = ('SurveyID', *RESULT_COLUMNS)
DIAGNOSTIC_COLUMNS = ('dataset_id', 'detail')


@dataclass
class Survey:
    row: dict
    point: Point | None
    projects: set[str]
    year: int | None
    assessment: bool


def accuracy_assessment(value):
    return bool(re.search(r'accuracy[\s_-]*assessment|\bAA\b', str(value), re.I))


def load_surveys(path):
    columns, rows = read_csv(path)
    if missing := {'SurveyID', 'SurveyType', 'SurveyDate', 'ProjectCode', 'x', 'y'} - set(columns):
        raise ValueError(f'Survey CSV lacks columns: {sorted(missing)}')
    seen, surveys = set(), []
    for row in rows:
        if not row['SurveyID'] or row['SurveyID'] in seen:
            raise ValueError(f"SurveyID must be nonempty and unique: {row['SurveyID']!r}")
        seen.add(row['SurveyID'])
        point, year = None, None
        try:
            x, y = float(row['x']), float(row['y'])
            if math.isfinite(x) and math.isfinite(y):
                point = Point(x, y)
        except ValueError:
            pass
        try:
            year = date.fromisoformat(row['SurveyDate'][:10]).year
        except ValueError:
            pass  # A missing date affects preference, not polygon lookup or purity.
        surveys.append(Survey(row, point, projects(row['ProjectCode']), year,
                              accuracy_assessment(row['SurveyType'])))
    return columns, surveys


def polygon_geometry(geometry):
    if geometry is None or geometry.is_empty:
        return None
    if geometry.geom_type in {'Polygon', 'MultiPolygon'}:
        return geometry
    parts = [polygon_geometry(part) for part in getattr(geometry, 'geoms', ())]
    parts = [part for part in parts if part is not None]
    return union_all(parts) if parts else None


@dataclass
class Feature:
    fid: int
    geometry: object
    projects: set[str]
    years: set[int]
    label: object


class Tile:
    def __init__(self, features):
        self.features = features
        self.tree = STRtree([feature.geometry for feature in features])

    def hits(self, shape):
        return [self.features[int(i)] for i in self.tree.query(shape, predicate='intersects')]


class MapReader:
    """Read a 5 km tile plus enough margin for either purity square."""
    def __init__(self, source, cleaner):
        self.source, self.cleaner = source, cleaner
        info = pyogrio.read_info(source.path, layer=source.layer)
        if not info['crs'] or 'Polygon' not in (info['geometry_type'] or ''):
            raise ValueError('Map must have a CRS and a polygon layer')
        self.to_native = Transformer.from_crs(3310, info['crs'], always_xy=True)
        self.to_3310 = Transformer.from_crs(info['crs'], 3310, always_xy=True)
        self.same_crs = self.to_3310.source_crs == self.to_3310.target_crs
        self.bounds = box(*self.to_3310.transform_bounds(*info['total_bounds'], densify_pts=21))
        metadata_fields = {field_key(name) for name in PROJECT_FIELDS + YEAR_FIELDS}
        self.columns = [name for name in info['fields']
                        if label_field(name) or field_key(name) in metadata_fields]

    def tile(self, cell_x, cell_y):
        margin = max(SIDES) / 2
        bounds = (cell_x*TILE_SIZE-margin, cell_y*TILE_SIZE-margin,
                  (cell_x+1)*TILE_SIZE+margin, (cell_y+1)*TILE_SIZE+margin)
        native = self.to_native.transform_bounds(*bounds, densify_pts=21)
        meta, fids, wkbs, arrays = read(self.source.path, layer=self.source.layer,
                                      columns=self.columns, bbox=native, return_fids=True,
                                      force_2d=True, datetime_as_string=True)
        features = []
        for i, wkb in enumerate(wkbs):
            geometry = polygon_geometry(from_wkb(wkb))
            if geometry is None:
                continue
            if not self.same_crs:
                geometry = polygon_geometry(transform(geometry, self.to_3310.transform, interleaved=False))
            if geometry is None:
                continue
            values = {str(name): array[i] for name, array in zip(meta['fields'], arrays)}
            features.append(Feature(int(fids[i]), geometry,
                                    feature_projects(values) or self.source.projects,
                                    first_years(values) or self.source.years,
                                    self.cleaner.clean(values)))
        return Tile(features)


def square_purity(tile, point, alliance, side):
    """Purity is spatial uniformity within ONE map, independent of imagery years."""
    if not alliance:
        return 'unresolved', 'missing_label'
    square = box(point.x-side/2, point.y-side/2, point.x+side/2, point.y+side/2)
    pieces = []
    for feature in tile.hits(square):
        try:
            piece = feature.geometry.intersection(square)
        except GEOSException:
            piece = make_valid(feature.geometry).intersection(square)
        if piece.area <= AREA_TOLERANCE:
            continue
        if not feature.label.alliance:
            return 'not pure', 'unlabeled_polygon'
        if feature.label.alliance != alliance:
            return 'not pure', 'conflicting_alliance'
        pieces.append(piece)
    if square.difference(union_all(pieces)).area > AREA_TOLERANCE:
        return 'not pure', 'coverage_gap'
    return 'pure', 'full_coverage'


def annotate_map(source, surveys, point_tree, point_indices, cleaner):
    """Yield one result for each eligible polygon covering each survey point."""
    reader = MapReader(source, cleaner)
    groups = defaultdict(list)
    for j in point_tree.query(reader.bounds, predicate='intersects'):
        i = point_indices[int(j)]
        point = surveys[i].point
        groups[(math.floor(point.x/TILE_SIZE), math.floor(point.y/TILE_SIZE))].append(i)
    for cell, indices in sorted(groups.items()):
        tile = reader.tile(*cell)
        for i in indices:
            survey = surveys[i]
            purity = {}
            for feature in tile.hits(survey.point):
                if feature.projects and survey.projects and not feature.projects & survey.projects:
                    continue
                label = feature.label
                if label.alliance not in purity:
                    purity[label.alliance] = {side: square_purity(tile, survey.point, label.alliance, side)
                                             for side in SIDES}
                result = dict(SurveyID=survey.row['SurveyID'], map_dataset_id=source.dataset,
                              map_layer=source.layer, map_polygon_id=str(feature.fid),
                              map_alliance=label.alliance, map_label_field=label.field, map_label_raw=label.raw,
                              map_label_rule=label.rule, map_label_conflicts=json_text(label.conflicts),
                              map_project_code=';'.join(sorted(feature.projects)),
                              map_year=';'.join(map(str, sorted(feature.years))),
                              map_project_rule='same_project' if feature.projects & survey.projects else 'spatial_fallback',
                              map_status='matched' if label.alliance else 'missing_label')
                for side in SIDES:
                    result[f'map_purity_{side}m'], result[f'map_purity_{side}m_reason'] = purity[label.alliance][side]
                yield result


def select_map(survey, candidates):
    """Choose a preferred result after all map measurements have been collected."""
    result = dict.fromkeys(MAP_COLUMNS, '')
    result.update(map_status='no_project_polygon', map_candidate_count=len(candidates),
                  map_purity_135m='unresolved', map_purity_2240m='unresolved')
    if survey.point is None:
        result['map_status'] = 'invalid_coordinates'
        return result
    pool = [row for row in candidates if row['map_project_rule'] == 'same_project'] or candidates
    labeled = [row for row in pool if row['map_alliance']]
    if not labeled:
        if pool:
            result.update({column: pool[0][column] for column in RESULT_COLUMNS})
        return result
    available = {year for row in labeled for year in years(row['map_year'])}
    selected_year = None
    rule = 'unknown_year' if survey.year is not None else 'unknown_survey_date'
    if available and survey.year is not None:
        eligible = {y for y in available if y <= survey.year} if survey.assessment else {
            y for y in available if y >= survey.year}
        if eligible:
            selected_year = (max if survey.assessment else min)(eligible)
            rule = 'on_or_before' if survey.assessment else 'on_or_after'
        else:
            selected_year = min(available, key=lambda y: (abs(y-survey.year), y))
            rule = 'nearest_fallback'
        labeled = [row for row in labeled if selected_year in years(row['map_year'])]
    result['map_time_rule'] = rule
    if len({row['map_alliance'] for row in labeled}) > 1:
        result['map_status'] = 'ambiguous_alliance'
        return result
    # Ties with the same alliance use a stable source/polygon order. Every other
    # result, including its own purity, remains in the candidates CSV.
    chosen = min(labeled, key=lambda row: (row['map_dataset_id'], row['map_layer'], int(row['map_polygon_id'])))
    result.update({column: chosen[column] for column in RESULT_COLUMNS})
    if selected_year is not None:
        result['map_year'] = str(selected_year)
    return result


def annotate(surveys, sources, cleaner):
    point_indices = [i for i, survey in enumerate(surveys) if survey.point is not None]
    point_tree = STRtree([surveys[i].point for i in point_indices])
    candidates, errors = [], []
    for n, source in enumerate(sources, 1):
        try:
            candidates.extend(annotate_map(source, surveys, point_tree, point_indices, cleaner))
            print(f'Map {n}/{len(sources)}: {source.dataset}::{source.layer}', flush=True)
        except Exception as error:
            errors.append(dict(dataset_id=source.dataset, detail=str(error)))
            print(f'Map {n}/{len(sources)}: {source.dataset}: {error}', flush=True)
    by_survey = defaultdict(list)
    for candidate in candidates:
        by_survey[candidate['SurveyID']].append(candidate)
    output = [dict(survey.row) | select_map(survey, by_survey[survey.row['SurveyID']]) for survey in surveys]
    return output, candidates, errors


def write_survey_outputs(output_path, audit_path, columns, rows):
    """Keep survey measurements separate from audit details, joined by SurveyID."""
    clean_columns = [c for c in dict.fromkeys((*columns, *MAP_COLUMNS)) if c not in AUDIT_COLUMNS]
    write_csv(audit_path, ('SurveyID', *AUDIT_COLUMNS),
              ({c: row[c] for c in ('SurveyID', *AUDIT_COLUMNS)} for row in rows))
    write_csv(output_path, clean_columns,
              ({c: row[c] for c in clean_columns} for row in rows))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--surveys', type=Path, default=DEFAULT_SURVEYS)
    parser.add_argument('--map-catalog', type=Path, default=DEFAULT_CATALOG)
    parser.add_argument('--map-info', type=Path, default=DEFAULT_MAP_INFO)
    parser.add_argument('--reference', type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--output', type=Path, default=DEFAULT_SURVEYS.with_name('cleaned_ds1020_with_maps.csv'))
    parser.add_argument('--audit', type=Path, help='Defaults to <output stem>_audit.csv')
    parser.add_argument('--candidates', type=Path, help='Defaults to <output stem>_candidates.csv')
    parser.add_argument('--diagnostics', type=Path, help='Defaults to <output stem>_diagnostics.csv')
    args = parser.parse_args(argv)
    audit_path = args.audit or args.output.with_name(args.output.stem + '_audit.csv')
    candidates_path = args.candidates or args.output.with_name(args.output.stem + '_candidates.csv')
    diagnostics_path = args.diagnostics or args.output.with_name(args.output.stem + '_diagnostics.csv')
    inputs = {p.resolve() for p in (args.surveys, args.map_catalog, args.map_info, args.reference)}
    outputs = {p.resolve() for p in (args.output, audit_path, candidates_path, diagnostics_path)}
    if len(outputs) != 4 or inputs & outputs:
        parser.error('Output, audit, candidates, and diagnostics must be separate files and must not overwrite inputs')
    columns, surveys = load_surveys(args.surveys)
    sources, problems = load_sources(args.map_catalog, args.map_info)
    output, candidates, errors = annotate(surveys, sources, LabelCleaner(args.reference))
    errors.extend(dict(dataset_id='', detail=problem) for problem in problems)
    write_csv(candidates_path, CANDIDATE_COLUMNS, candidates)
    write_csv(diagnostics_path, DIAGNOSTIC_COLUMNS, errors)
    write_survey_outputs(args.output, audit_path, columns, output)
    print(f'Wrote {len(candidates):,} polygon results to {candidates_path}')
    print(f'Wrote {len(output):,} surveys to {args.output}: {dict(Counter(r["map_status"] for r in output))}')
    print(f'Audit: {audit_path}')
    return int(bool(errors))


if __name__ == '__main__':
    raise SystemExit(main())
