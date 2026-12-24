"""Checkpoints and coverage reports for hosted OlmoEarth embeddings."""
from pathlib import Path
import numpy as np
import pandas as pd


def feature_columns(size: int) -> list[str]:
    return [f"embedding_{i:03d}" for i in range(size)]


def read_existing(path: Path, size: int) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_parquet(path)
    required = {"survey_point_id", "olmoearth_status", *feature_columns(size)}
    if not required.issubset(frame.columns) or frame.survey_point_id.duplicated().any():
        raise ValueError(f"Incompatible or duplicate rows in {path}; choose a separate output")
    frame["survey_point_id"] = frame.survey_point_id.astype(str)
    return frame


def successful_ids(frame: pd.DataFrame, size: int) -> set[str]:
    if frame.empty:
        return set()
    valid = frame.olmoearth_status.eq("ok") & np.isfinite(frame[feature_columns(size)].to_numpy(dtype=float)).all(axis=1)
    return set(frame.loc[valid, "survey_point_id"])


def save_rows(path: Path, existing: pd.DataFrame, rows: list[dict]) -> pd.DataFrame:
    """Replace attempted IDs only, preserving all other points, including outside scope."""
    if rows:
        fresh = pd.DataFrame(rows)
        if not existing.empty:
            existing = existing.loc[~existing.survey_point_id.isin(fresh.survey_point_id)]
        existing = pd.concat([existing, fresh], ignore_index=True) if not existing.empty else fresh
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp.parquet")
        existing.to_parquet(temporary, index=False)
        temporary.replace(path)
    return existing


def report_coverage(points: pd.DataFrame, frame: pd.DataFrame, size: int, path: Path) -> int:
    """Write original point columns so missing.csv can also drive imagery downloads."""
    missing = points.loc[~points.survey_point_id.isin(successful_ids(frame, size))].copy()
    if not frame.empty and "olmoearth_error" in frame:
        errors = frame.set_index("survey_point_id").olmoearth_error
        missing["olmoearth_error"] = missing.survey_point_id.map(errors).fillna("No embedding row")
    path.parent.mkdir(parents=True, exist_ok=True)
    missing.to_csv(path, index=False)
    print(f"Coverage: {len(points) - len(missing):,}/{len(points):,}; missing-point CSV: {path}", flush=True)
    if not missing.empty and "split" in missing:
        groups = ["split", "test_type"] if "test_type" in missing else ["split"]
        print(missing.groupby(groups, dropna=False).size().to_string(), flush=True)
    return len(missing)
