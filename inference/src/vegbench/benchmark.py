"""Read benchmark releases without changing survey identity or split membership."""

import hashlib
from pathlib import Path

import pandas as pd

from .core.prediction_utils import TARGET_COLUMNS, TEST_SPLITS, select_training_budget

REGIMES = ('fixed_all_years', 'fixed_s2', 'coregistered_s2')
ALIASES = {
    'survey_point_id': 'SurveyID',
    **{f'survey_{target}': column for target, column in TARGET_COLUMNS.items()},
    'survey_cwhr_names': 'CWHR',
    'survey_calveg_names': 'CalVeg',
    'survey_whr13_names': 'WHR13',
}


def checksum(path: Path) -> str:
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def validate_ids(values: pd.Series, label: str) -> pd.Series:
    if values.isna().any():
        raise ValueError(f'{label}: survey IDs must not be missing')
    values = values.astype(str)
    if values.str.strip().eq('').any() or values.duplicated().any():
        raise ValueError(f'{label}: survey IDs must be nonempty and unique')
    return values


def load_benchmark(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str)
    for alias, canonical in ALIASES.items():
        if alias not in frame:
            continue
        if canonical in frame:
            if not frame[alias].fillna('').equals(frame[canonical].fillna('')):
                raise ValueError(f'Conflicting benchmark columns: {alias}, {canonical}')
            frame = frame.drop(columns=alias)
        else:
            frame = frame.rename(columns={alias: canonical})
    if not {'SurveyID', 'split'} <= set(frame):
        raise ValueError('Benchmark must contain SurveyID (or survey_point_id) and split')
    frame['SurveyID'] = validate_ids(frame.SurveyID, 'Benchmark')
    if not frame['split'].isin(('train', 'val', *TEST_SPLITS)).all():
        raise ValueError('Benchmark contains invalid split membership; keep zero_shot.csv separate')
    return frame


def select_regime(frame: pd.DataFrame, regime: str) -> pd.DataFrame:
    if regime == 'fixed_all_years':
        return frame.copy()
    if regime not in REGIMES:
        raise ValueError(f'Unknown regime: {regime}')
    if 'SurveyDate' in frame:
        years = pd.to_datetime(frame.SurveyDate, errors='coerce', format='mixed').dt.year
        selected = years.ge(2017)
    elif 'survey_year_ge_2017' in frame:
        values = frame.survey_year_ge_2017.astype(str).str.lower()
        if not values.isin(('true', 'false', '1', '0')).all():
            raise ValueError('survey_year_ge_2017 must contain booleans or 0/1')
        selected = values.isin(('true', '1'))
    else:
        raise ValueError('Temporal regimes require SurveyDate or survey_year_ge_2017')
    result = frame.loc[selected].copy()
    if result.empty:
        raise ValueError('No 2017+ surveys in the selected benchmark')
    return result


def training_rows(train: pd.DataFrame, budget: float, seed: int,
                  ids_path: Path | None = None) -> pd.DataFrame:
    if not 0 < budget <= 1:
        raise ValueError('budget must be in (0, 1]')
    if ids_path is None:
        return select_training_budget(train, budget, seed)
    if budget != 1:
        raise ValueError('Use either --train-ids or a reduced --budget')
    supplied = pd.read_csv(ids_path, dtype=str)
    column = 'survey_point_id' if 'survey_point_id' in supplied else 'SurveyID'
    if column not in supplied:
        raise ValueError('Training IDs CSV needs survey_point_id or SurveyID')
    ids = validate_ids(supplied[column], 'Training IDs')
    if ids.empty or not set(ids) <= set(train.survey_point_id):
        raise ValueError('Training IDs must be a nonempty subset of labeled benchmark train rows')
    return train.loc[train.survey_point_id.isin(ids)].copy()
