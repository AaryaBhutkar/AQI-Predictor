"""Preprocessing for the AQI Predictor project.

The key safety rule is that numeric AQI may be used only to complete or audit
labels. It must never be included in the final model feature matrix.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from src.features import CLASS_ORDER, DATE_COLUMN, TARGET_COLUMN, create_time_features
from src.utils import require_columns

AQI_COLUMN = "AQI"
CITY_COLUMN = "City"

AQI_BUCKET_BINS = [-np.inf, 50, 100, 200, 300, 400, np.inf]
AQI_BUCKET_LABELS = CLASS_ORDER


def load_data(path: str | Path = "data/city_day.csv") -> pd.DataFrame:
    """Load the city-day AQI dataset from CSV."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Place city_day.csv in the data folder "
            "or pass --data-path to src/train.py."
        )
    return pd.read_csv(path)


def clean_dates(df: pd.DataFrame, date_col: str = DATE_COLUMN) -> pd.DataFrame:
    """Parse the Date column and remove rows with invalid dates."""
    require_columns(df, [date_col], context="date cleaning")
    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col], errors="coerce")
    out = out.dropna(subset=[date_col]).copy()
    return out


def city_wise_interpolation(
    df: pd.DataFrame,
    group_col: str = CITY_COLUMN,
    date_col: str = DATE_COLUMN,
    numeric_cols: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """Interpolate numeric columns within each city after sorting by date.

    This avoids using a measurement sequence from one city to impute another
    city's missing pollutant values.
    """
    require_columns(df, [group_col, date_col], context="city-wise interpolation")
    out = df.copy().sort_values([group_col, date_col])

    if numeric_cols is None:
        numeric_cols = out.select_dtypes(include=[np.number]).columns.tolist()

    for col in numeric_cols:
        if col not in out.columns:
            continue
        out[col] = out.groupby(group_col, group_keys=False)[col].apply(
            lambda s: s.interpolate(method="linear", limit_direction="both")
        )
    return out


def median_fallback(
    df: pd.DataFrame,
    columns: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """Fill any remaining numeric missing values with each column median."""
    out = df.copy()
    if columns is None:
        columns = out.select_dtypes(include=[np.number]).columns.tolist()

    for col in columns:
        if col in out.columns and pd.api.types.is_numeric_dtype(out[col]):
            median_value = out[col].median()
            out[col] = out[col].fillna(median_value)
    return out


def aqi_to_bucket(aqi_values: pd.Series) -> pd.Series:
    """Convert numeric AQI values into AQI_Bucket labels."""
    return pd.cut(
        aqi_values,
        bins=AQI_BUCKET_BINS,
        labels=AQI_BUCKET_LABELS,
        include_lowest=True,
    ).astype(object)


def handle_missing_labels(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    aqi_col: str = AQI_COLUMN,
    fill_from_aqi: bool = True,
) -> pd.DataFrame:
    """Fill missing AQI_Bucket labels from AQI, then keep valid labels only.

    AQI is used here only as a source for the target label. It is not a safe
    input feature and must be excluded from X during feature selection.
    """
    require_columns(df, [target_col], context="label handling")
    out = df.copy()

    if fill_from_aqi and aqi_col in out.columns:
        missing_target = out[target_col].isna()
        if missing_target.any():
            derived_labels = aqi_to_bucket(out.loc[missing_target, aqi_col])
            out.loc[missing_target, target_col] = derived_labels

    return remove_invalid_rows(out, target_col=target_col)


def remove_invalid_rows(df: pd.DataFrame, target_col: str = TARGET_COLUMN) -> pd.DataFrame:
    """Drop rows with missing/unknown targets or missing core identifiers."""
    require_columns(df, [CITY_COLUMN, DATE_COLUMN, target_col], context="invalid row removal")
    out = df.copy()
    out = out.dropna(subset=[CITY_COLUMN, DATE_COLUMN, target_col])
    out = out[out[target_col].isin(CLASS_ORDER)].copy()
    out[target_col] = pd.Categorical(out[target_col], categories=CLASS_ORDER, ordered=True)
    return out


def safe_preprocess(
    data: str | Path | pd.DataFrame = "data/city_day.csv",
    fill_labels_from_aqi: bool = True,
    interpolate_numeric: bool = True,
    median_fill: bool = True,
    add_time_features: bool = True,
) -> pd.DataFrame:
    """Run the leakage-aware preprocessing pipeline used by the final project.

    Steps:
    1. Load data and parse dates.
    2. Sort by City and Date.
    3. Interpolate numeric columns within each city.
    4. Use a median fallback for any remaining numeric missing values.
    5. Fill missing AQI_Bucket labels from AQI when possible.
    6. Add Year, Month, and Season features.

    Numeric AQI remains in the returned DataFrame only for auditing or label
    understanding. The feature selection code excludes it from safe X matrices.
    """
    if isinstance(data, (str, Path)):
        df = load_data(data)
    else:
        df = data.copy()

    df = clean_dates(df)
    df = df.sort_values([CITY_COLUMN, DATE_COLUMN]).copy()

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if interpolate_numeric:
        df = city_wise_interpolation(df, numeric_cols=numeric_cols)

    if median_fill:
        df = median_fallback(df, columns=numeric_cols)

    df = handle_missing_labels(df, fill_from_aqi=fill_labels_from_aqi)

    if add_time_features:
        df = create_time_features(df)
        df = remove_invalid_rows(df)

    return df.reset_index(drop=True)


def missing_values_table(df: pd.DataFrame) -> pd.DataFrame:
    """Return a missing value summary table sorted by missing percentage."""
    missing_count = df.isna().sum()
    missing_percent = 100 * missing_count / len(df)
    summary = pd.DataFrame(
        {
            "missing_values": missing_count,
            "missing_percent": missing_percent.round(2),
        }
    )
    return summary[summary["missing_values"] > 0].sort_values(
        "missing_percent", ascending=False
    )
