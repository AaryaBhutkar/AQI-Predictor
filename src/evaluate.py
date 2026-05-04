"""Evaluation and plotting utilities for AQI classification models."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)

from src.features import CLASS_ORDER
from src.utils import ensure_dir, safe_filename, save_dataframe, save_figure


def compute_metrics(
    y_true,
    y_pred,
    labels: Iterable[str] = CLASS_ORDER,
) -> dict:
    """Compute the core metrics used for model selection and reporting."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=list(labels), zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", labels=list(labels), zero_division=0),
    }


def classification_report_df(y_true, y_pred, labels: Iterable[str] = CLASS_ORDER) -> pd.DataFrame:
    """Return sklearn's classification report as a tidy DataFrame."""
    report = classification_report(
        y_true,
        y_pred,
        labels=list(labels),
        output_dict=True,
        zero_division=0,
    )
    df = pd.DataFrame(report).transpose().reset_index().rename(columns={"index": "class"})
    return df


def confusion_matrix_df(y_true, y_pred, labels: Iterable[str] = CLASS_ORDER) -> pd.DataFrame:
    """Return a labeled confusion matrix DataFrame."""
    labels = list(labels)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(cm, index=labels, columns=labels)


def per_class_recall_df(y_true, y_pred, labels: Iterable[str] = CLASS_ORDER) -> pd.DataFrame:
    """Return per-class recall and support."""
    labels = list(labels)
    recalls = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    support = pd.Series(y_true).value_counts().reindex(labels, fill_value=0).values
    return pd.DataFrame({"class": labels, "recall": recalls, "support": support})


def plot_confusion_matrix(
    y_true,
    y_pred,
    output_path: str | Path,
    labels: Iterable[str] = CLASS_ORDER,
    title: str = "Confusion Matrix",
) -> Path:
    """Save a confusion matrix heatmap using Matplotlib."""
    labels = list(labels)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(cm)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_yticklabels(labels)

    threshold = cm.max() / 2 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm[i, j]}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
                fontsize=9,
            )

    fig.tight_layout()
    return save_figure(fig, output_path)


def plot_per_class_recall(
    recall_df: pd.DataFrame,
    output_path: str | Path,
    title: str = "Per-Class Recall",
) -> Path:
    """Save a bar chart of recall by AQI class."""
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(recall_df["class"], recall_df["recall"])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Recall")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=30)
    for idx, value in enumerate(recall_df["recall"]):
        ax.text(idx, value + 0.02, f"{value:.2f}", ha="center", fontsize=9)
    fig.tight_layout()
    return save_figure(fig, output_path)


def plot_metric_comparison(
    metrics_df: pd.DataFrame,
    metric_col: str,
    output_path: str | Path,
    title: Optional[str] = None,
    label_col: str = "model",
) -> Path:
    """Save a bar chart comparing a metric across models or experiments."""
    if metric_col not in metrics_df.columns:
        raise KeyError(f"Metric column '{metric_col}' not found in metrics DataFrame.")

    plot_df = metrics_df.copy()
    if label_col not in plot_df.columns:
        label_col = plot_df.columns[0]
    plot_df = plot_df.sort_values(metric_col, ascending=False)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(plot_df[label_col].astype(str), plot_df[metric_col])
    ax.set_ylim(0, max(1.0, float(plot_df[metric_col].max()) + 0.05))
    ax.set_ylabel(metric_col.replace("_", " ").title())
    ax.set_title(title or f"{metric_col.replace('_', ' ').title()} Comparison")
    ax.tick_params(axis="x", rotation=35)
    for idx, value in enumerate(plot_df[metric_col]):
        ax.text(idx, value + 0.01, f"{value:.3f}", ha="center", fontsize=9)
    fig.tight_layout()
    return save_figure(fig, output_path)


def get_pipeline_feature_names(model) -> list[str]:
    """Extract feature names after preprocessing when possible."""
    if hasattr(model, "named_steps") and "preprocess" in model.named_steps:
        preprocess = model.named_steps["preprocess"]
        try:
            return list(preprocess.get_feature_names_out())
        except Exception:
            pass
    return []


def get_model_estimator(model):
    """Return the final estimator from a sklearn or imblearn pipeline."""
    if hasattr(model, "named_steps") and "model" in model.named_steps:
        return model.named_steps["model"]
    return model


def feature_importance_df(model, top_n: int = 20) -> pd.DataFrame:
    """Return a feature importance DataFrame for tree-based models."""
    estimator = get_model_estimator(model)
    if not hasattr(estimator, "feature_importances_"):
        return pd.DataFrame(columns=["feature", "importance"])

    importances = estimator.feature_importances_
    feature_names = get_pipeline_feature_names(model)
    if not feature_names or len(feature_names) != len(importances):
        feature_names = [f"feature_{i}" for i in range(len(importances))]

    df = pd.DataFrame({"feature": feature_names, "importance": importances})
    df = df.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)
    return df


def plot_feature_importance(
    model,
    output_path: str | Path,
    top_n: int = 20,
    title: str = "Top Feature Importances",
) -> Path:
    """Save a horizontal feature importance chart."""
    importance = feature_importance_df(model, top_n=top_n)
    if importance.empty:
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.axis("off")
        ax.text(0.5, 0.5, "Feature importances are not available for this model.", ha="center")
        return save_figure(fig, output_path)

    plot_df = importance.sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(plot_df["feature"], plot_df["importance"])
    ax.set_xlabel("Importance")
    ax.set_title(title)
    fig.tight_layout()
    return save_figure(fig, output_path)


def evaluate_model(
    model_name: str,
    model,
    X_test: pd.DataFrame,
    y_test,
    results_dir: str | Path,
    prefix: str = "final",
    labels: Iterable[str] = CLASS_ORDER,
    save_artifacts: bool = True,
) -> tuple[dict, pd.Series]:
    """Predict, compute metrics, and optionally save report artifacts."""
    labels = list(labels)
    results_dir = ensure_dir(results_dir)
    y_pred = model.predict(X_test)

    metrics = compute_metrics(y_test, y_pred, labels=labels)
    metrics.update({"model": model_name, "experiment": prefix})

    if save_artifacts:
        stem = safe_filename(prefix)
        report_df = classification_report_df(y_test, y_pred, labels=labels)
        recall_df = per_class_recall_df(y_test, y_pred, labels=labels)
        cm_df = confusion_matrix_df(y_test, y_pred, labels=labels)

        save_dataframe(report_df, results_dir / f"{stem}_classification_report.csv")
        save_dataframe(recall_df, results_dir / f"{stem}_per_class_recall.csv")
        save_dataframe(cm_df.reset_index().rename(columns={"index": "actual"}), results_dir / f"{stem}_confusion_matrix.csv")
        plot_confusion_matrix(
            y_test,
            y_pred,
            results_dir / f"{stem}_confusion_matrix.png",
            labels=labels,
            title=f"{model_name} - {prefix}",
        )
        plot_per_class_recall(
            recall_df,
            results_dir / f"{stem}_per_class_recall.png",
            title=f"Per-Class Recall - {model_name}",
        )

    return metrics, pd.Series(y_pred, index=getattr(X_test, "index", None), name="prediction")
