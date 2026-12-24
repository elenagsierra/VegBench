"""Read the current benchmark without importing model libraries."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

DEFAULT_SURVEYS = Path(__file__).resolve().parents[2] / 'a_make_benchmark/ii_split/benchmark.csv'


def load_surveys(data_variant='coregistered', path=None):
    from data_variants import DATA_VARIANTS, FIXED_DATE

    if data_variant not in DATA_VARIANTS:
        raise ValueError(f'Unknown data variant: {data_variant}')
    path = path or os.environ.get('VEGBENCH_SURVEYS_CSV', DEFAULT_SURVEYS)
    frame = pd.read_csv(path, dtype={'SurveyID': str}, low_memory=False)
    if frame.SurveyID.isna().any() or frame.SurveyID.duplicated().any():
        raise ValueError('Benchmark SurveyID must be nonempty and unique')
    frame['survey_point_id'] = frame.SurveyID
    frame['alliance_label'] = frame.Alliance
    frame['survey_datetime'] = pd.to_datetime(frame.SurveyDate, errors='coerce', utc=True, format='mixed')
    if data_variant == 'coregistered':
        frame = frame.loc[frame.survey_datetime.dt.year.ge(2017)].copy()
    frame = frame.loc[frame.alliance_label.notna()].copy()
    frame['requested_datetime'] = pd.Timestamp(FIXED_DATE, tz='UTC') if data_variant == 'fixed' else frame.survey_datetime
    frame['longitude'], frame['latitude'] = Transformer.from_crs(3310, 4326, always_xy=True).transform(
        frame.x.to_numpy(), frame.y.to_numpy())
    if not np.isfinite(frame[['longitude', 'latitude']].to_numpy()).all():
        raise ValueError('Benchmark coordinates must be finite')
    return frame.reset_index(drop=True)
