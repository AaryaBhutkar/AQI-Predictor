"""Feature engineering and safe feature selection for AQI classification."""

from __future__ import annotations

from typing import Dict, List, Sequence

import pandas as pd

TARGET_COLUMN = "AQI_Bucket"
DATE_COLUMN = "Date"
CITY_COLUMN = "City"
LEAKAGE_COLUMNS = ["AQI"]

CLASS_ORDER = [
    "Good",
    "Satisfactory",
    "Moderate",
    "Poor",
    "Very Poor",
    "Severe",
]

POLLUTANT_FEATURES = [
    "PM2.5",
    "PM10",
    "NO",
    "NO2",
    "NOx",
    "NH3",
    "CO",
    "SO2",
    "O3",
    "Benzene",
    "Toluene",
    "Xylene",
]

BTX_FEATURES = ["Benzene", "Toluene", "Xylene"]
CORE_POLLUTANT_FEATURES = [c for c in POLLUTANT_FEATURES if c not in BTX_FEATURES]
TIME_NUMERIC_FEATURES = ["Year", "Month"]
TIME_CATEGORICAL_FEATURES = ["Season"]
DEFAULT_CATEGORICAL_FEATURES = [CITY_COLUMN, "Season"]


def month_to_season(month: int) -> str:
    """Map month number to an India-oriented broad season label."""
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Summer"
    if month in (6, 7, 8, 9):
        return "Monsoon"
    if month in (10, 11):
        return "Post-Monsoon"
    return "Unknown"


def create_time_features(df: pd.DataFrame, date_col: str = DATE_COLUMN) -> pd.DataFrame:
    """Create Year, Month, and Season features from the Date column."""
    if date_col not in df.columns:
        raise KeyError(f"Date column '{date_col}' is required for time feature engineering.")

    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col], errors="coerce")
    out["Year"] = out[date_col].dt.year.astype("Int64")
    out["Month"] = out[date_col].dt.month.astype("Int64")
    out["Season"] = out["Month"].apply(lambda x: month_to_season(int(x)) if pd.notna(x) else "Unknown")
    return out


def get_feature_groups(
    include_city: bool = True,
    include_time: bool = True,
    include_btx: bool = True,
) -> Dict[str, List[str]]:
    """Return numeric, categorical, and full safe feature lists.

    Numeric AQI is intentionally never returned because AQI_Bucket is derived
    from AQI. Including AQI as an input feature would be target leakage.
    """
    numeric = CORE_POLLUTANT_FEATURES.copy()
    if include_btx:
        numeric.extend(BTX_FEATURES)

    categorical: List[str] = []
    if include_city:
        categorical.append(CITY_COLUMN)

    if include_time:
        numeric.extend(TIME_NUMERIC_FEATURES)
        categorical.extend(TIME_CATEGORICAL_FEATURES)

    all_features = numeric + categorical
    leakage_audit(all_features)

    return {
        "numeric": numeric,
        "categorical": categorical,
        "all": all_features,
    }


def select_safe_features(
    df: pd.DataFrame,
    include_city: bool = True,
    include_time: bool = True,
    include_btx: bool = True,
) -> tuple[pd.DataFrame, Dict[str, List[str]]]:
    """Select the safe feature matrix and return it with its feature groups."""
    groups = get_feature_groups(
        include_city=include_city,
        include_time=include_time,
        include_btx=include_btx,
    )

    missing = [col for col in groups["all"] if col not in df.columns]
    if missing:
        raise KeyError(f"Safe feature columns are missing from the DataFrame: {missing}")

    leakage_audit(groups["all"])
    return df[groups["all"]].copy(), groups


def separate_feature_types(feature_names: Sequence[str]) -> Dict[str, List[str]]:
    """Separate a list of safe feature names into numeric and categorical groups."""
    leakage_audit(feature_names)
    categorical = [col for col in feature_names if col in DEFAULT_CATEGORICAL_FEATURES]
    numeric = [col for col in feature_names if col not in categorical]
    return {"numeric": numeric, "categorical": categorical, "all": list(feature_names)}


def leakage_audit(feature_names: Sequence[str]) -> None:
    """Raise an error if any known leakage feature is present in model inputs."""
    lower_to_original = {str(col).lower(): str(col) for col in feature_names}
    leakage_found = []
    for leakage_col in LEAKAGE_COLUMNS:
        if leakage_col.lower() in lower_to_original:
            leakage_found.append(lower_to_original[leakage_col.lower()])

    if leakage_found:
        raise ValueError(
            "Target leakage detected. Do not include these columns in X: "
            f"{leakage_found}. AQI_Bucket is derived from numeric AQI."
        )
