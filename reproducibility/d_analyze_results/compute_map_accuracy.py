"""Score expert map labels on AA test surveys using the benchmark reference hierarchy."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEFAULT_BENCHMARK = REPO / 'reproducibility/a_make_benchmark/ii_split/benchmark.csv'
DEFAULT_REFERENCE = REPO / 'reproducibility/a_make_benchmark/i_clean/reference.csv'
PARENTS = ('Group', 'Macrogroup', 'Division', 'Formation')


def normalize(value):
    if pd.isna(value):
        return ''
    text = re.sub(r'\s*\[pending\]\s*$', '', str(value), flags=re.I)
    return re.sub(r'\s*[-–—]\s*', '-', ' '.join(text.casefold().split()))


def resolve_map_hierarchy(labels, reference):
    """Resolve each parent independently; never use survey truth to resolve a map."""
    needed = {'alliance', *(name.lower() for name in PARENTS)}
    if needed - set(reference):
        raise ValueError(f'Reference lacks columns: {sorted(needed - set(reference))}')
    grouped = {key: rows for key, rows in reference.groupby(reference.alliance.map(normalize)) if key}
    records = []
    for label in sorted(set(labels)):
        key = normalize(label)
        candidates = grouped.get(key)
        record = {'map_alliance': label, 'reference_matches': 0 if candidates is None else len(candidates)}
        for parent in PARENTS:
            values = set() if candidates is None else {normalize(v) for v in candidates[parent.lower()]} - {''}
            status = ('unknown_alliance' if candidates is None else
                      'missing' if not values else 'resolved' if len(values) == 1 else 'ambiguous')
            record[f'map_{parent}'] = next(iter(values)) if len(values) == 1 else ''
            record[f'{parent.lower()}_status'] = status
        records.append(record)
    columns = ['map_alliance', 'reference_matches',
               *(item for parent in PARENTS for item in (f'map_{parent}', f'{parent.lower()}_status'))]
    return pd.DataFrame(records, columns=columns)


def evaluate_map_points(benchmark, reference, project_codes=None):
    required = {'SurveyID', 'split', 'Alliance', 'map_alliance', *PARENTS}
    if required - set(benchmark):
        raise ValueError(f'Benchmark lacks columns: {sorted(required - set(benchmark))}')
    if benchmark.SurveyID.isna().any() or benchmark.SurveyID.duplicated().any():
        raise ValueError('SurveyID must be nonempty and unique')
    aa = benchmark['split'].eq('test_aa')
    if 'test_type' in benchmark:
        aa |= benchmark['split'].eq('test') & benchmark.test_type.eq('acc')
    if project_codes:
        aa &= benchmark.ProjectCode.isin(project_codes)
    label = benchmark.map_alliance.map(normalize)
    mapped = ~label.isin({'', 'missing map', 'missing label', 'unresolved'})
    truth = benchmark.Alliance.map(normalize)
    points = benchmark.loc[aa & mapped & truth.ne('')].copy()
    audit = resolve_map_hierarchy(points.map_alliance, reference)
    points = points.merge(audit, on='map_alliance', how='left', validate='many_to_one')
    points['survey_point_id'] = points.SurveyID.astype(str)
    points['map_correct'] = points.Alliance.map(normalize).eq(points.map_alliance.map(normalize))
    seen = set(benchmark.loc[benchmark['split'].eq('train'), 'Alliance'].map(normalize)) - {''}
    points['true_class_in_train'] = points.Alliance.map(normalize).isin(seen)
    complete = pd.Series(True, index=points.index)
    lower_bound = np.zeros(len(points), dtype=float)
    for parent, score in [('Formation', 1), ('Division', 2), ('Macrogroup', 3), ('Group', 4)]:
        actual = points[parent].map(normalize)
        predicted = points[f'map_{parent}']
        complete &= actual.ne('') & points[f'{parent.lower()}_status'].eq('resolved')
        lower_bound[actual.ne('') & predicted.ne('') & actual.eq(predicted)] = score
    lower_bound[points.map_correct.to_numpy()] = 5
    points['hierarchy_eligible'] = complete | points.map_correct
    points['aa_score_lower_bound_0_to_5'] = lower_bound
    points['aa_score_0_to_5'] = np.where(points.hierarchy_eligible, lower_bound, np.nan)
    points['hierarchical_accuracy'] = points.aa_score_0_to_5 / 5
    coverage = {'aa_rows': int(aa.sum()), 'aa_rows_with_map_label': int((aa & mapped).sum()),
                'aa_rows_with_map_and_truth': len(points),
                'excluded_missing_map_label': int((aa & ~mapped).sum()),
                'excluded_missing_truth': int((aa & mapped & truth.eq('')).sum())}
    return points, audit, coverage


def summarize(points, cohort, project_code='all'):
    recalls = points.groupby('Alliance').map_correct.mean()
    return {'cohort': cohort, 'project_code': project_code, 'n': len(points),
            'alliance_count': len(recalls),
            'accuracy': float(points.map_correct.mean()) if len(points) else None,
            'mean_alliance_recall': float(recalls.mean()) if len(recalls) else None,
            'hierarchy_evaluated_rows': int(points.hierarchy_eligible.sum()),
            'hierarchy_unresolved_rows': int((~points.hierarchy_eligible).sum()),
            'hierarchical_accuracy': float(points.hierarchical_accuracy.mean()) if points.hierarchy_eligible.any() else None,
            'hierarchical_accuracy_lower_bound': float(points.aa_score_lower_bound_0_to_5.mean() / 5) if len(points) else None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument('--reference', type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--output-dir', type=Path, default=HERE / 'map_metrics')
    parser.add_argument('--project-codes', nargs='+', help='Optional project filter, e.g. SSNF')
    args = parser.parse_args(argv)
    benchmark = pd.read_csv(args.benchmark, dtype={'SurveyID': str}, low_memory=False)
    reference = pd.read_csv(args.reference, dtype=str, keep_default_na=False)
    points, audit, coverage = evaluate_map_points(benchmark, reference, args.project_codes)
    rows = []
    for name, frame in [('all_mapped_aa', points), ('train_seen_mapped_aa', points.loc[points.true_class_in_train])]:
        rows.append(summarize(frame, name))
        if 'ProjectCode' in frame:
            rows.extend(summarize(group, name, code) for code, group in frame.groupby('ProjectCode'))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    points.to_csv(args.output_dir / 'map_predictions.csv', index=False)
    audit.to_csv(args.output_dir / 'map_hierarchy_resolution.csv', index=False)
    pd.DataFrame(rows).to_csv(args.output_dir / 'map_metrics.csv', index=False)
    recalls = points.groupby('Alliance').map_correct.agg(['mean', 'size']).rename(columns={'mean': 'recall', 'size': 'n'})
    recalls.to_csv(args.output_dir / 'map_alliance_recalls.csv')
    coverage.update(benchmark=str(args.benchmark.resolve()), reference=str(args.reference.resolve()),
                    benchmark_sha256=hashlib.sha256(args.benchmark.read_bytes()).hexdigest(),
                    reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
                    project_codes=args.project_codes)
    (args.output_dir / 'provenance.json').write_text(json.dumps(coverage, indent=2) + '\n')
    print(f'Scored {len(points):,} AA surveys with map labels; outputs: {args.output_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
