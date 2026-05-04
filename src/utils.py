"""Utility helpers for the AQI Predictor project."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

RANDOM_STATE = 42
CLASS_ORDER = [
    "Good",
    "Satisfactory",
    "Moderate",
    "Poor",
    "Very Poor",
    "Severe",
]


def set_random_seed(seed: int = RANDOM_STATE) -> None:
    """Set the most important random seeds used in this project."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def ensure_dir(path: str | Path) -> Path:
    """Create a folder if it does not already exist and return it as a Path."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def create_project_dirs(base_dir: str | Path = ".") -> None:
    """Create the standard project folders used by the training script."""
    base_dir = Path(base_dir)
    for folder in [
        "data",
        "notebooks",
        "src",
        "models",
        "results",
        "report_assets/figures_for_report",
    ]:
        ensure_dir(base_dir / folder)


def save_dataframe(df: pd.DataFrame, path: str | Path, index: bool = False) -> Path:
    """Save a DataFrame to CSV after creating the parent folder."""
    path = Path(path)
    ensure_dir(path.parent)
    df.to_csv(path, index=index)
    return path


def save_figure(fig, path: str | Path, dpi: int = 150, close: bool = True) -> Path:
    """Save a Matplotlib figure and optionally close it."""
    import matplotlib.pyplot as plt

    path = Path(path)
    ensure_dir(path.parent)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    if close:
        plt.close(fig)
    return path


def print_metric_summary(metrics_df: pd.DataFrame, sort_by: str = "macro_f1") -> None:
    """Print a compact metric table sorted by the requested metric."""
    if metrics_df.empty:
        print("No metrics to summarize.")
        return

    view = metrics_df.copy()
    if sort_by in view.columns:
        view = view.sort_values(sort_by, ascending=False)
    display_cols = [c for c in ["experiment", "model", "accuracy", "macro_f1", "weighted_f1"] if c in view.columns]
    print(view[display_cols].to_string(index=False))


def safe_filename(name: str) -> str:
    """Convert an experiment/model name into a safe lowercase filename stem."""
    return (
        name.lower()
        .replace("+", "plus")
        .replace("/", "_")
        .replace(" ", "_")
        .replace("__", "_")
        .replace("(", "")
        .replace(")", "")
    )


def require_columns(df: pd.DataFrame, columns: Iterable[str], context: Optional[str] = None) -> None:
    """Raise a helpful error if required columns are missing."""
    missing = [col for col in columns if col not in df.columns]
    if missing:
        prefix = f"Missing columns for {context}:" if context else "Missing required columns:"
        raise KeyError(f"{prefix} {missing}")
