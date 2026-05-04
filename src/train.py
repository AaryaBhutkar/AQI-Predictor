"""Train, validate, tune, and evaluate AQI Predictor models.

Run from the repository root:

    python -m src.train --data-path data/city_day.csv

For a faster smoke test:

    python -m src.train --data-path data/city_day.csv --quick
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple

# Allow both `python -m src.train` and `python src/train.py` from the repo root.
if __package__ is None or __package__ == "":
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    GroupShuffleSplit,
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from src.evaluate import (
    classification_report_df,
    confusion_matrix_df,
    evaluate_model,
    feature_importance_df,
    per_class_recall_df,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_metric_comparison,
    plot_per_class_recall,
)
from src.features import (
    CLASS_ORDER,
    DATE_COLUMN,
    TARGET_COLUMN,
    get_feature_groups,
    leakage_audit,
    select_safe_features,
)
from src.preprocessing import safe_preprocess
from src.utils import (
    RANDOM_STATE,
    create_project_dirs,
    ensure_dir,
    print_metric_summary,
    save_dataframe,
    set_random_seed,
)


def make_one_hot_encoder():
    """Create a dense OneHotEncoder compatible with multiple sklearn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def make_onehot_preprocessor(numeric_features, categorical_features) -> ColumnTransformer:
    """Preprocess numeric and categorical features for standard sklearn models."""
    transformers = []
    if numeric_features:
        transformers.append(("num", SimpleImputer(strategy="median"), numeric_features))
    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", make_one_hot_encoder()),
            ]
        )
        transformers.append(("cat", categorical_pipeline, categorical_features))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0,
        verbose_feature_names_out=False,
    )


def make_ordinal_preprocessor(numeric_features, categorical_features) -> ColumnTransformer:
    """Preprocess features for SMOTENC by ordinal-encoding categorical columns."""
    transformers = []
    if numeric_features:
        transformers.append(("num", SimpleImputer(strategy="median"), numeric_features))
    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "ordinal",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    ),
                ),
            ]
        )
        transformers.append(("cat", categorical_pipeline, categorical_features))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0,
        verbose_feature_names_out=False,
    )


def build_rf_pipeline(
    numeric_features,
    categorical_features,
    random_state: int = RANDOM_STATE,
    n_estimators: int = 150,
    class_weight: Optional[str] = "balanced_subsample",
    max_depth: Optional[int] = None,
    min_samples_leaf: int = 1,
) -> Pipeline:
    """Build a leakage-safe Random Forest pipeline."""
    preprocessor = make_onehot_preprocessor(numeric_features, categorical_features)
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
        class_weight=class_weight,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def build_extra_trees_pipeline(
    numeric_features,
    categorical_features,
    random_state: int = RANDOM_STATE,
    n_estimators: int = 150,
) -> Pipeline:
    """Build an ExtraTrees classifier pipeline."""
    preprocessor = make_onehot_preprocessor(numeric_features, categorical_features)
    model = ExtraTreesClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
        class_weight="balanced",
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def build_gradient_boosting_pipeline(
    numeric_features,
    categorical_features,
    random_state: int = RANDOM_STATE,
    n_estimators: int = 80,
) -> Pipeline:
    """Build a Gradient Boosting classifier pipeline."""
    preprocessor = make_onehot_preprocessor(numeric_features, categorical_features)
    model = GradientBoostingClassifier(
        n_estimators=n_estimators,
        learning_rate=0.08,
        random_state=random_state,
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def build_hist_gradient_boosting_pipeline(
    numeric_features,
    categorical_features,
    random_state: int = RANDOM_STATE,
    max_iter: int = 150,
) -> Pipeline:
    """Build a HistGradientBoosting classifier pipeline."""
    preprocessor = make_onehot_preprocessor(numeric_features, categorical_features)
    model = HistGradientBoostingClassifier(
        max_iter=max_iter,
        learning_rate=0.08,
        l2_regularization=0.01,
        random_state=random_state,
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", model)])


def build_smote_rf_pipeline(
    numeric_features,
    categorical_features,
    random_state: int = RANDOM_STATE,
    n_estimators: int = 150,
    k_neighbors: int = 3,
) -> ImbPipeline:
    """Build a SMOTENC + Random Forest pipeline.

    SMOTENC is placed inside an imblearn Pipeline, so it is applied only when
    fit() is called on training data. It is never applied to the test split.
    """
    leakage_audit(list(numeric_features) + list(categorical_features))
    preprocessor = make_ordinal_preprocessor(numeric_features, categorical_features)
    categorical_indices = list(
        range(len(numeric_features), len(numeric_features) + len(categorical_features))
    )

    smote = SMOTENC(
        categorical_features=categorical_indices,
        random_state=random_state,
        k_neighbors=k_neighbors,
    )
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
        class_weight=None,
        min_samples_leaf=1,
    )
    return ImbPipeline(steps=[("preprocess", preprocessor), ("smote", smote), ("model", model)])


def stratified_random_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.20,
    random_state: int = RANDOM_STATE,
):
    """Create the required stratified random 80/20 split."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def time_aware_split(
    df: pd.DataFrame,
    feature_columns,
    target_col: str = TARGET_COLUMN,
    date_col: str = DATE_COLUMN,
    cutoff: str = "2020-01-01",
):
    """Train on earlier dates and test on the later period."""
    cutoff_timestamp = pd.Timestamp(cutoff)
    train_df = df[df[date_col] < cutoff_timestamp].copy()
    test_df = df[df[date_col] >= cutoff_timestamp].copy()

    if train_df.empty or test_df.empty:
        raise ValueError(
            f"Time-aware split failed. Cutoff {cutoff} produced "
            f"{len(train_df)} train rows and {len(test_df)} test rows."
        )

    return (
        train_df[feature_columns],
        test_df[feature_columns],
        train_df[target_col],
        test_df[target_col],
    )


def city_holdout_split(
    df: pd.DataFrame,
    feature_columns,
    target_col: str = TARGET_COLUMN,
    group_col: str = "City",
    test_size: float = 0.20,
    random_state: int = RANDOM_STATE,
):
    """Train on some cities and test on held-out unseen cities."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(df[feature_columns], df[target_col], groups=df[group_col]))
    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()
    return (
        train_df[feature_columns],
        test_df[feature_columns],
        train_df[target_col],
        test_df[target_col],
        sorted(test_df[group_col].unique().tolist()),
    )


def tune_random_forest(
    X_train,
    y_train,
    numeric_features,
    categorical_features,
    random_state: int = RANDOM_STATE,
    n_iter: int = 6,
    cv_splits: int = 3,
) -> RandomizedSearchCV:
    """Run a practical RandomizedSearchCV tuned for macro-F1."""
    base_pipeline = build_rf_pipeline(
        numeric_features,
        categorical_features,
        random_state=random_state,
        n_estimators=150,
    )
    param_distributions = {
        "model__n_estimators": [120, 180, 240, 320],
        "model__max_depth": [None, 12, 20, 30],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", "log2", None],
        "model__class_weight": ["balanced", "balanced_subsample"],
    }
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    search = RandomizedSearchCV(
        base_pipeline,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring="f1_macro",
        cv=cv,
        n_jobs=1,
        random_state=random_state,
        verbose=0,
    )
    search.fit(X_train, y_train)
    return search


def train_model_comparison(
    df: pd.DataFrame,
    results_dir: str | Path,
    quick: bool = False,
    run_tuning: bool = True,
    include_boosting: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, object], tuple, dict]:
    """Train and compare safe models on the stratified random split."""
    X, groups = select_safe_features(df, include_city=True, include_time=True, include_btx=True)
    y = df[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = stratified_random_split(X, y)

    rf_estimators = 80 if quick else 150
    smote_estimators = 100 if quick else 180
    boosting_estimators = 50 if quick else 80
    hgb_iter = 80 if quick else 150

    numeric = groups["numeric"]
    categorical = groups["categorical"]

    models: Dict[str, object] = {
        "Random Forest": build_rf_pipeline(
            numeric,
            categorical,
            n_estimators=rf_estimators,
            class_weight="balanced_subsample",
        ),
        "ExtraTrees": build_extra_trees_pipeline(
            numeric,
            categorical,
            n_estimators=rf_estimators,
        ),
        "SMOTENC + Random Forest": build_smote_rf_pipeline(
            numeric,
            categorical,
            n_estimators=smote_estimators,
        ),
    }

    if include_boosting:
        models["Gradient Boosting"] = build_gradient_boosting_pipeline(
            numeric,
            categorical,
            n_estimators=boosting_estimators,
        )
        models["HistGradientBoosting"] = build_hist_gradient_boosting_pipeline(
            numeric,
            categorical,
            max_iter=hgb_iter,
        )

    if run_tuning:
        tuning_iter = 3 if quick else 6
        search = tune_random_forest(
            X_train,
            y_train,
            numeric,
            categorical,
            n_iter=tuning_iter,
            cv_splits=3,
        )
        models["Tuned Random Forest"] = search.best_estimator_
        tuning_summary = {
            "best_params": search.best_params_,
            "best_cv_macro_f1": search.best_score_,
        }
    else:
        models["Tuned Random Forest"] = build_rf_pipeline(
            numeric,
            categorical,
            n_estimators=180 if not quick else 100,
            class_weight="balanced_subsample",
            max_depth=None,
            min_samples_leaf=1,
        )
        tuning_summary = {"best_params": "not_run", "best_cv_macro_f1": np.nan}

    rows = []
    fitted_models: Dict[str, object] = {}
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        metrics, _ = evaluate_model(
            name,
            model,
            X_test,
            y_test,
            results_dir=results_dir,
            prefix=f"model_comparison_{name}",
            save_artifacts=False,
        )
        rows.append(metrics)
        fitted_models[name] = model

    metrics_df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)
    save_dataframe(metrics_df, Path(results_dir) / "metrics_summary.csv")
    plot_metric_comparison(
        metrics_df,
        metric_col="macro_f1",
        output_path=Path(results_dir) / "macro_f1_comparison.png",
        title="Safe Model Macro-F1 Comparison",
        label_col="model",
    )
    plot_metric_comparison(
        metrics_df,
        metric_col="accuracy",
        output_path=Path(results_dir) / "accuracy_comparison.png",
        title="Safe Model Accuracy Comparison",
        label_col="model",
    )

    return metrics_df, fitted_models, (X_train, X_test, y_train, y_test), tuning_summary


def run_validation_experiments(
    df: pd.DataFrame,
    results_dir: str | Path,
    quick: bool = False,
) -> pd.DataFrame:
    """Evaluate the main safe model under random, time-aware, and city holdout splits."""
    X, groups = select_safe_features(df, include_city=True, include_time=True, include_btx=True)
    y = df[TARGET_COLUMN]
    numeric = groups["numeric"]
    categorical = groups["categorical"]
    feature_columns = groups["all"]
    n_estimators = 40 if quick else 140

    split_payloads = []
    split_payloads.append((
        "Stratified random 80/20",
        *stratified_random_split(X, y),
        "Random 20% test split stratified by AQI_Bucket.",
    ))

    split_payloads.append((
        "Time-aware 2020 holdout",
        *time_aware_split(df, feature_columns, cutoff="2020-01-01"),
        "Train on 2015-2019 and test on 2020 records.",
    ))

    X_train_c, X_test_c, y_train_c, y_test_c, holdout_cities = city_holdout_split(df, feature_columns)
    split_payloads.append((
        "City holdout",
        X_train_c,
        X_test_c,
        y_train_c,
        y_test_c,
        "Test cities: " + "; ".join(holdout_cities),
    ))

    rows = []
    for split_name, X_train, X_test, y_train, y_test, notes in split_payloads:
        print(f"Validation experiment: {split_name}")
        model = build_smote_rf_pipeline(
            numeric,
            categorical,
            n_estimators=n_estimators,
        )
        model.fit(X_train, y_train)
        metrics, _ = evaluate_model(
            "SMOTENC + Random Forest",
            model,
            X_test,
            y_test,
            results_dir=results_dir,
            prefix=split_name,
            save_artifacts=True,
        )
        metrics["validation_setup"] = split_name
        metrics["notes"] = notes
        rows.append(metrics)

    validation_df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    save_dataframe(validation_df, Path(results_dir) / "validation_summary.csv")
    plot_metric_comparison(
        validation_df,
        metric_col="macro_f1",
        output_path=Path(results_dir) / "validation_macro_f1_comparison.png",
        title="Validation Setup Macro-F1 Comparison",
        label_col="validation_setup",
    )
    return validation_df


def run_ablation_studies(
    df: pd.DataFrame,
    results_dir: str | Path,
    quick: bool = False,
) -> pd.DataFrame:
    """Run feature and modeling ablations on the stratified split."""
    configs = [
        {
            "ablation": "Pollutant-only features",
            "include_city": False,
            "include_time": False,
            "include_btx": False,
            "smote": False,
            "class_weight": "balanced_subsample",
        },
        {
            "ablation": "Pollutants + City",
            "include_city": True,
            "include_time": False,
            "include_btx": False,
            "smote": False,
            "class_weight": "balanced_subsample",
        },
        {
            "ablation": "Pollutants + Time features",
            "include_city": False,
            "include_time": True,
            "include_btx": False,
            "smote": False,
            "class_weight": "balanced_subsample",
        },
        {
            "ablation": "Pollutants + City + Time features",
            "include_city": True,
            "include_time": True,
            "include_btx": False,
            "smote": False,
            "class_weight": "balanced_subsample",
        },
        {
            "ablation": "With BTX features",
            "include_city": True,
            "include_time": True,
            "include_btx": True,
            "smote": False,
            "class_weight": "balanced_subsample",
        },
        {
            "ablation": "Without BTX features",
            "include_city": True,
            "include_time": True,
            "include_btx": False,
            "smote": False,
            "class_weight": "balanced_subsample",
        },
        {
            "ablation": "With SMOTENC",
            "include_city": True,
            "include_time": True,
            "include_btx": True,
            "smote": True,
            "class_weight": None,
        },
        {
            "ablation": "Without SMOTENC",
            "include_city": True,
            "include_time": True,
            "include_btx": True,
            "smote": False,
            "class_weight": "balanced_subsample",
        },
        {
            "ablation": "With class_weight",
            "include_city": True,
            "include_time": True,
            "include_btx": True,
            "smote": False,
            "class_weight": "balanced_subsample",
        },
        {
            "ablation": "Without class_weight",
            "include_city": True,
            "include_time": True,
            "include_btx": True,
            "smote": False,
            "class_weight": None,
        },
    ]

    rows = []
    n_estimators = 50 if quick else 120
    for cfg in configs:
        print(f"Ablation: {cfg['ablation']}")
        X, groups = select_safe_features(
            df,
            include_city=cfg["include_city"],
            include_time=cfg["include_time"],
            include_btx=cfg["include_btx"],
        )
        y = df[TARGET_COLUMN]
        X_train, X_test, y_train, y_test = stratified_random_split(X, y)
        numeric = groups["numeric"]
        categorical = groups["categorical"]

        if cfg["smote"]:
            model = build_smote_rf_pipeline(
                numeric,
                categorical,
                n_estimators=n_estimators,
            )
        else:
            model = build_rf_pipeline(
                numeric,
                categorical,
                n_estimators=n_estimators,
                class_weight=cfg["class_weight"],
            )

        model.fit(X_train, y_train)
        metrics, _ = evaluate_model(
            cfg["ablation"],
            model,
            X_test,
            y_test,
            results_dir=results_dir,
            prefix=f"ablation_{cfg['ablation']}",
            save_artifacts=False,
        )
        metrics.update(cfg)
        rows.append(metrics)

    ablation_df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)
    save_dataframe(ablation_df, Path(results_dir) / "ablation_summary.csv")
    plot_metric_comparison(
        ablation_df,
        metric_col="macro_f1",
        output_path=Path(results_dir) / "ablation_results_chart.png",
        title="Ablation Study Macro-F1 Comparison",
        label_col="ablation",
    )
    return ablation_df


def save_final_model_and_artifacts(
    best_name: str,
    best_model,
    split_data: tuple,
    groups: dict,
    results_dir: str | Path,
    models_dir: str | Path,
) -> Path:
    """Save final model, classification report, confusion matrix, and importances."""
    _, X_test, _, y_test = split_data
    y_pred = best_model.predict(X_test)

    results_dir = ensure_dir(results_dir)
    models_dir = ensure_dir(models_dir)

    report_df = classification_report_df(y_test, y_pred)
    recall_df = per_class_recall_df(y_test, y_pred)
    cm_df = confusion_matrix_df(y_test, y_pred)
    importance_df = feature_importance_df(best_model, top_n=25)

    save_dataframe(report_df, Path(results_dir) / "classification_report.csv")
    save_dataframe(recall_df, Path(results_dir) / "per_class_recall.csv")
    save_dataframe(cm_df.reset_index().rename(columns={"index": "actual"}), Path(results_dir) / "confusion_matrix.csv")
    save_dataframe(importance_df, Path(results_dir) / "feature_importance.csv")

    plot_confusion_matrix(
        y_test,
        y_pred,
        Path(results_dir) / "confusion_matrix.png",
        title=f"Final Safe Model: {best_name}",
    )
    plot_per_class_recall(
        recall_df,
        Path(results_dir) / "per_class_recall.png",
        title=f"Per-Class Recall: {best_name}",
    )
    plot_feature_importance(
        best_model,
        Path(results_dir) / "feature_importance.png",
        title=f"Feature Importance: {best_name}",
    )

    model_bundle = {
        "model": best_model,
        "model_name": best_name,
        "safe_features": groups["all"],
        "numeric_features": groups["numeric"],
        "categorical_features": groups["categorical"],
        "class_order": CLASS_ORDER,
        "leakage_rule": "Numeric AQI is excluded from model inputs because AQI_Bucket is derived from AQI.",
    }
    output_path = Path(models_dir) / "final_aqi_model.joblib"
    joblib.dump(model_bundle, output_path)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the AQI Predictor final project models.")
    parser.add_argument("--data-path", default="data/city_day.csv", help="Path to city_day.csv")
    parser.add_argument("--results-dir", default="results", help="Folder for metrics and plots")
    parser.add_argument("--models-dir", default="models", help="Folder for saved model artifacts")
    parser.add_argument("--quick", action="store_true", help="Use smaller model settings for a faster smoke test")
    parser.add_argument("--skip-tuning", action="store_true", help="Skip RandomizedSearchCV tuning")
    parser.add_argument("--include-boosting", action="store_true", help="Also train Gradient Boosting and HistGradientBoosting models")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_random_seed(RANDOM_STATE)
    create_project_dirs(".")
    ensure_dir(args.results_dir)
    ensure_dir(args.models_dir)

    print("Loading and preprocessing data...")
    df = safe_preprocess(args.data_path)
    print(f"Preprocessed shape: {df.shape}")
    print("Target distribution:")
    print(df[TARGET_COLUMN].value_counts().reindex(CLASS_ORDER).to_string())

    print("\nRunning model comparison...")
    metrics_df, fitted_models, split_data, tuning_summary = train_model_comparison(
        df,
        results_dir=args.results_dir,
        quick=args.quick,
        run_tuning=not args.skip_tuning,
        include_boosting=args.include_boosting,
    )
    print_metric_summary(metrics_df)

    groups = get_feature_groups(include_city=True, include_time=True, include_btx=True)
    best_name = metrics_df.iloc[0]["model"]
    best_model = fitted_models[best_name]
    print(f"\nBest model by macro-F1: {best_name}")
    print(f"Tuning summary: {tuning_summary}")

    final_model_path = save_final_model_and_artifacts(
        best_name,
        best_model,
        split_data,
        groups,
        results_dir=args.results_dir,
        models_dir=args.models_dir,
    )
    print(f"Saved final model to: {final_model_path}")

    print("\nRunning stronger validation experiments...")
    validation_df = run_validation_experiments(df, results_dir=args.results_dir, quick=args.quick)
    validation_print = validation_df.copy()
    validation_print["model"] = validation_print["validation_setup"]
    print_metric_summary(validation_print)

    print("\nRunning ablation studies...")
    ablation_df = run_ablation_studies(df, results_dir=args.results_dir, quick=args.quick)
    print_metric_summary(ablation_df)

    print("\nDone. Review the results folder for CSV summaries and PNG figures.")


if __name__ == "__main__":
    main()
