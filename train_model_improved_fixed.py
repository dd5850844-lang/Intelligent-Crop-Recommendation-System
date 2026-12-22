from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    r2_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# Keep these paths and artifact filenames compatible with the existing app.py.
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = BASE_DIR / "data" / "crop_recommendation_79_classes.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

NUMERIC_FEATURES = [
    "N", "P", "K", "temperature", "humidity", "ph", "rainfall"
]
CROP_TARGET = "label"
YIELD_TARGET = "yield_tonnes_per_ha"
SOURCE_COLUMN = "data_source"
ORIGINAL_SOURCE = "original_dataset"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and fairly evaluate crop classification and yield models."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--cv-folds", type=int, default=5)
    return parser.parse_args()


def load_and_validate(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Check the CSV filename inside the project's data folder."
        )

    df = pd.read_csv(path)
    required = NUMERIC_FEATURES + [CROP_TARGET, YIELD_TARGET, SOURCE_COLUMN]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    for column in NUMERIC_FEATURES + [YIELD_TARGET]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df[CROP_TARGET] = df[CROP_TARGET].astype("string").str.strip()
    df[SOURCE_COLUMN] = (
        df[SOURCE_COLUMN].astype("string").str.strip().str.lower()
    )

    before_validation = len(df)
    df = df.dropna(subset=required).copy()
    df = df[df[CROP_TARGET].ne("")].copy()

    numeric_values = df[NUMERIC_FEATURES + [YIELD_TARGET]].to_numpy(dtype=float)
    finite_rows = np.isfinite(numeric_values).all(axis=1)
    df = df.loc[finite_rows].copy()

    # Do not train on synthetic or estimated regional assignments.
    source_counts = df[SOURCE_COLUMN].value_counts(dropna=False).to_dict()
    original = df[df[SOURCE_COLUMN].eq(ORIGINAL_SOURCE)].copy()
    if original.empty:
        raise ValueError(
            f"No rows are marked '{ORIGINAL_SOURCE}'. "
            "Training on synthetic/estimated regional assignments is disabled."
        )

    # Classification: identical measured inputs + same crop provide no new
    # independent classification observation, so retain one such row.
    classification_df = original.drop_duplicates(
        subset=NUMERIC_FEATURES + [CROP_TARGET],
        keep="first",
    ).copy()

    crop_counts = classification_df[CROP_TARGET].value_counts()
    if len(crop_counts) < 2:
        raise ValueError("At least two crop classes are required.")
    if int(crop_counts.min()) < 6:
        raise ValueError(
            "Every crop class needs at least 6 unique observations for "
            f"stratified CV. Low-count classes: {crop_counts[crop_counts < 6].to_dict()}"
        )

    # Yield: do not collapse rows merely because predictors and crop match.
    # Different yield values may be distinct observations. Remove only exact
    # duplicates across all yield-model inputs and the yield target.
    yield_df = original.drop_duplicates(
        subset=NUMERIC_FEATURES + [CROP_TARGET, YIELD_TARGET],
        keep="first",
    ).copy()

    if (yield_df[YIELD_TARGET] <= 0).any():
        bad_count = int((yield_df[YIELD_TARGET] <= 0).sum())
        raise ValueError(
            f"Found {bad_count} non-positive yield values. "
            "Review these records in the CSV before training."
        )

    print("\n=== DATASET CHECK ===")
    print(f"CSV rows: {before_validation:,}")
    print(f"Rows after missing/non-finite checks: {len(df):,}")
    print("Source counts:", source_counts)
    print(f"Original-source rows: {len(original):,}")
    print(f"Classification rows after deduplication: {len(classification_df):,}")
    print(f"Yield rows after exact-row deduplication: {len(yield_df):,}")
    print(f"Crop classes: {classification_df[CROP_TARGET].nunique()}")
    print(
        "Rows per crop (minimum / median / maximum):",
        int(crop_counts.min()),
        float(crop_counts.median()),
        int(crop_counts.max()),
    )
    print(
        "Yield range (tonnes/ha):",
        round(float(yield_df[YIELD_TARGET].min()), 3),
        "to",
        round(float(yield_df[YIELD_TARGET].max()), 3),
    )
    print(
        "Note: very high yield values should be checked against their "
        "original source and units; this script does not silently remove them."
    )

    return classification_df, yield_df, source_counts


def make_scaled_pipeline(model):
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )


def classifier_candidates(random_state: int):
    # Each candidate exposes predict_proba, which the current Streamlit app
    # may use to display confidence/top-crop probabilities.
    return {
        "SVM_RBF": make_scaled_pipeline(
            SVC(
                kernel="rbf",
                C=3.0,
                gamma="scale",
                probability=True,
                random_state=random_state,
                cache_size=1000,
            )
        ),
        "Random Forest": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=400,
                        max_features="sqrt",
                        min_samples_split=2,
                        min_samples_leaf=1,
                        class_weight="balanced_subsample",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Extra Trees": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    ExtraTreesClassifier(
                        n_estimators=400,
                        max_features="sqrt",
                        min_samples_split=2,
                        min_samples_leaf=1,
                        class_weight="balanced",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "KNN": make_scaled_pipeline(
            KNeighborsClassifier(n_neighbors=9, weights="distance")
        ),
    }


def make_yield_pipeline(random_state: int):
    # The yield model uses the seven measured values plus crop identity.
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_FEATURES,
            ),
            (
                "crop",
                OneHotEncoder(handle_unknown="ignore"),
                [CROP_TARGET],
            ),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=400,
                    min_samples_leaf=2,
                    max_features=1.0,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def main():
    args = parse_args()
    if not 0.10 <= args.test_size <= 0.40:
        raise ValueError("--test-size must be between 0.10 and 0.40.")
    if args.cv_folds < 3:
        raise ValueError("--cv-folds must be at least 3.")

    classification_df, yield_df, source_counts = load_and_validate(args.data)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    X = classification_df[NUMERIC_FEATURES].copy()
    y = classification_df[CROP_TARGET].astype(str).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    min_train_class = int(y_train.value_counts().min())
    if min_train_class < args.cv_folds:
        raise ValueError(
            f"At least {args.cv_folds} training records per crop are needed "
            "for the requested stratified cross-validation."
        )

    cv = StratifiedKFold(
        n_splits=args.cv_folds,
        shuffle=True,
        random_state=args.random_state,
    )
    scoring = {
        "accuracy": "accuracy",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
        "f1_macro": "f1_macro",
    }

    cv_rows = []
    fitted_candidates = {}
    print(f"\n=== CLASSIFICATION: {args.cv_folds}-FOLD CV ON TRAINING DATA ===")

    for name, estimator in classifier_candidates(args.random_state).items():
        print(f"Evaluating {name} ...")
        scores = cross_validate(
            estimator,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            return_train_score=False,
            error_score="raise",
        )

        row = {"model": name}
        for metric in scoring:
            values = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values, ddof=1))
        cv_rows.append(row)
        fitted_candidates[name] = estimator

        print(
            f"{name}: accuracy={row['accuracy_mean']:.4f}, "
            f"macro_precision={row['precision_macro_mean']:.4f}, "
            f"macro_recall={row['recall_macro_mean']:.4f}, "
            f"macro_F1={row['f1_macro_mean']:.4f}"
        )

    cv_table = pd.DataFrame(cv_rows).sort_values(
        ["f1_macro_mean", "accuracy_mean"],
        ascending=False,
    ).reset_index(drop=True)

    selected_name = str(cv_table.loc[0, "model"])
    selected_model = fitted_candidates[selected_name]

    # Evaluate exactly once on the untouched held-out test partition.
    selected_model.fit(X_train, y_train)
    predictions = selected_model.predict(X_test)

    crop_metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_macro": float(
            precision_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_test, predictions, average="macro", zero_division=0)
        ),
    }

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0,
    )
    labels = list(selected_model.classes_)
    cm = confusion_matrix(y_test, predictions, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(
        REPORT_DIR / "confusion_matrix.csv",
        index=True,
    )

    # Refit the chosen model on all eligible classification records for app use.
    selected_model.fit(X, y)
    joblib.dump(selected_model, MODEL_DIR / "crop_model.joblib")

    print("\n=== HELD-OUT CLASSIFICATION TEST ===")
    print(f"Selected model by CV macro F1: {selected_name}")
    print(json.dumps(crop_metrics, indent=2))
    print(classification_report(y_test, predictions, zero_division=0))

    # Yield evaluation uses its own data split and only original-source rows.
    X_yield = yield_df[NUMERIC_FEATURES + [CROP_TARGET]].copy()
    y_yield = yield_df[YIELD_TARGET].astype(float).copy()

    X_y_train, X_y_test, y_y_train, y_y_test = train_test_split(
        X_yield,
        y_yield,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    yield_model = make_yield_pipeline(args.random_state)
    yield_model.fit(X_y_train, y_y_train)
    yield_predictions = yield_model.predict(X_y_test)

    rmse = math.sqrt(mean_squared_error(y_y_test, yield_predictions))
    yield_metrics = {
        "mae": float(mean_absolute_error(y_y_test, yield_predictions)),
        "rmse": float(rmse),
        "r2": (
            float(r2_score(y_y_test, yield_predictions))
            if len(y_y_test) > 1
            else None
        ),
        "test_rows": int(len(y_y_test)),
        "yield_min": float(yield_df[YIELD_TARGET].min()),
        "yield_max": float(yield_df[YIELD_TARGET].max()),
    }

    # Refit on all eligible yield rows for app use.
    yield_model.fit(X_yield, y_yield)
    joblib.dump(yield_model, MODEL_DIR / "yield_model.joblib")

    metrics_payload = {
        "dataset": str(args.data),
        "usable_classification_rows": int(len(classification_df)),
        "usable_yield_rows": int(len(yield_df)),
        "crop_classes": int(classification_df[CROP_TARGET].nunique()),
        "selected_classifier": selected_name,
        "classification": crop_metrics,
        "classification_report": report,
        "cross_validation": cv_table.round(6).to_dict(orient="records"),
        "yield_regression": yield_metrics,
        "data_source_counts": {
            str(key): int(value) for key, value in source_counts.items()
        },
        "methodology": {
            "classification_split": (
                f"stratified {1 - args.test_size:.0%}/"
                f"{args.test_size:.0%} train/test"
            ),
            "classification_cross_validation": (
                f"{args.cv_folds}-fold StratifiedKFold on training partition only"
            ),
            "classifier_features": NUMERIC_FEATURES,
            "yield_features": NUMERIC_FEATURES + [CROP_TARGET],
            "training_source": ORIGINAL_SOURCE,
            "synthetic_and_estimated_rows_excluded": True,
            "classification_duplicate_rule": (
                "Duplicate seven numeric inputs plus crop label removed."
            ),
            "yield_duplicate_rule": (
                "Only exact duplicates across predictors, crop label and yield removed."
            ),
            "test_set_used_for_model_selection": False,
        },
    }

    with (REPORT_DIR / "model_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics_payload, handle, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay

        fig, ax = plt.subplots(
            figsize=(max(12, len(labels) * 0.30), max(10, len(labels) * 0.28))
        )
        ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=labels,
        ).plot(
            ax=ax,
            xticks_rotation=90,
            colorbar=False,
            cmap="Greens",
            values_format="d",
        )
        ax.set_title(f"Confusion Matrix — {selected_name}")
        fig.tight_layout()
        fig.savefig(
            REPORT_DIR / "confusion_matrix.png",
            dpi=180,
            bbox_inches="tight",
        )
        plt.close(fig)
    except ImportError:
        print("matplotlib is not installed; confusion_matrix.csv was saved.")

    print("\n=== HELD-OUT YIELD REGRESSION TEST ===")
    print(json.dumps(yield_metrics, indent=2))
    print("\nSaved compatible project artifacts:")
    print(f"  {MODEL_DIR / 'crop_model.joblib'}")
    print(f"  {MODEL_DIR / 'yield_model.joblib'}")
    print(f"  {REPORT_DIR / 'model_metrics.json'}")
    print(f"  {REPORT_DIR / 'confusion_matrix.csv'}")
    print(f"  {REPORT_DIR / 'confusion_matrix.png'}")
    print("\nTraining completed. Review the measured results; do not assume accuracy improved.")


if __name__ == "__main__":
    main()
