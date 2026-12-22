from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    HistGradientBoostingClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    mean_absolute_error, mean_squared_error, precision_score, recall_score, r2_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = BASE_DIR / "data" / "crop_recommendation_79_classes.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

NUMERIC_FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
CROP_TARGET = "label"
YIELD_TARGET = "yield_tonnes_per_ha"
SOURCE_COLUMN = "data_source"
ORIGINAL_SOURCE = "original_dataset"


def parse_args():
    parser = argparse.ArgumentParser(description="Compare improved crop classifiers and train yield model.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--cv-folds", type=int, default=5)
    return parser.parse_args()


def load_and_validate(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    required = NUMERIC_FEATURES + [CROP_TARGET, YIELD_TARGET, SOURCE_COLUMN]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required CSV columns: {missing}")

    for c in NUMERIC_FEATURES + [YIELD_TARGET]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[CROP_TARGET] = df[CROP_TARGET].astype("string").str.strip()
    df[SOURCE_COLUMN] = df[SOURCE_COLUMN].astype("string").str.strip().str.lower()
    df = df.dropna(subset=required).copy()
    df = df[df[CROP_TARGET].ne("")].copy()
    finite = np.isfinite(df[NUMERIC_FEATURES + [YIELD_TARGET]].to_numpy(dtype=float)).all(axis=1)
    df = df.loc[finite].copy()

    source_counts = df[SOURCE_COLUMN].value_counts(dropna=False).to_dict()
    original = df[df[SOURCE_COLUMN].eq(ORIGINAL_SOURCE)].copy()
    if original.empty:
        raise ValueError("No original_dataset rows found. Synthetic/estimated rows will not be used.")

    # Keep the same duplicate rule as the previous training script.
    classification_df = original.drop_duplicates(
        subset=NUMERIC_FEATURES + [CROP_TARGET], keep="first"
    ).copy()
    yield_df = original.drop_duplicates(
        subset=NUMERIC_FEATURES + [CROP_TARGET, YIELD_TARGET], keep="first"
    ).copy()

    counts = classification_df[CROP_TARGET].value_counts()
    if len(counts) < 2 or int(counts.min()) < 6:
        raise ValueError("Each crop class needs at least 6 unique rows for stratified CV.")
    if (yield_df[YIELD_TARGET] <= 0).any():
        raise ValueError("Yield values must be positive. Check the CSV source and units.")

    print("\n=== DATASET CHECK ===")
    print(f"CSV rows: {len(df):,}")
    print(f"Original-source rows: {len(original):,}")
    print(f"Classification rows after deduplication: {len(classification_df):,}")
    print(f"Yield rows: {len(yield_df):,}")
    print(f"Crop classes: {len(counts)}")
    print("Rows per crop (min/median/max):",
          int(counts.min()), float(counts.median()), int(counts.max()))
    print("Source counts:", source_counts)
    print("Training uses only the seven measured numeric features.")
    print("State and season are not used as classifier inputs.")
    return classification_df, yield_df, source_counts


def scaled(model):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model),
    ])


def classifier_candidates(seed: int):
    # The original class counts are almost balanced (mostly 100 rows/class).
    # Therefore, unweighted models are tested instead of forcing class weights.
    return {
        "Extra Trees (unweighted)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", ExtraTreesClassifier(
                n_estimators=500, max_features=0.8, min_samples_leaf=1,
                class_weight=None, random_state=seed, n_jobs=-1
            )),
        ]),
        "Random Forest (unweighted)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=500, max_features=0.8, min_samples_leaf=1,
                class_weight=None, random_state=seed, n_jobs=-1
            )),
        ]),
        "Random Forest (balanced benchmark)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=400, max_features="sqrt", min_samples_leaf=1,
                class_weight="balanced_subsample", random_state=seed, n_jobs=-1
            )),
        ]),
        "Extra Trees (balanced benchmark)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", ExtraTreesClassifier(
                n_estimators=400, max_features="sqrt", min_samples_leaf=1,
                class_weight="balanced", random_state=seed, n_jobs=-1
            )),
        ]),
        "SVM RBF C=5": scaled(SVC(
            kernel="rbf", C=5.0, gamma="scale", probability=True,
            random_state=seed, cache_size=1000
        )),
        "SVM RBF C=10": scaled(SVC(
            kernel="rbf", C=10.0, gamma="scale", probability=True,
            random_state=seed, cache_size=1000
        )),
        "KNN distance": scaled(KNeighborsClassifier(n_neighbors=9, weights="distance")),
        "Histogram Gradient Boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingClassifier(
                max_iter=250, learning_rate=0.08, max_leaf_nodes=31,
                l2_regularization=2.0, random_state=seed
            )),
        ]),
    }


def make_yield_pipeline(seed: int):
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder

    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), NUMERIC_FEATURES),
        ("crop", OneHotEncoder(handle_unknown="ignore"), [CROP_TARGET]),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=400, min_samples_leaf=2, max_features=1.0,
            random_state=seed, n_jobs=-1
        )),
    ])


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
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )
    if int(y_train.value_counts().min()) < args.cv_folds:
        raise ValueError("Not enough training rows in a crop class for requested CV folds.")

    cv = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=args.random_state)
    scoring = {
        "accuracy": "accuracy",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
        "f1_macro": "f1_macro",
    }

    rows = []
    candidates = classifier_candidates(args.random_state)
    print(f"\n=== {args.cv_folds}-FOLD CV: CLASSIFIER COMPARISON ===")
    for name, estimator in candidates.items():
        print(f"\nTesting {name} ...", flush=True)
        scores = cross_validate(
            estimator, X_train, y_train, cv=cv, scoring=scoring,
            n_jobs=1, return_train_score=False, error_score="raise"
        )
        row = {"model": name}
        for metric in scoring:
            vals = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = float(np.mean(vals))
            row[f"{metric}_std"] = float(np.std(vals, ddof=1))
        # Equal importance for all four requested classification metrics.
        row["combined_score"] = float(np.mean([
            row["accuracy_mean"], row["precision_macro_mean"],
            row["recall_macro_mean"], row["f1_macro_mean"]
        ]))
        rows.append(row)
        print(
            f"Accuracy={row['accuracy_mean']:.4f} | "
            f"Macro precision={row['precision_macro_mean']:.4f} | "
            f"Macro recall={row['recall_macro_mean']:.4f} | "
            f"Macro F1={row['f1_macro_mean']:.4f} | "
            f"Combined={row['combined_score']:.4f}",
            flush=True
        )

    comparison = pd.DataFrame(rows).sort_values(
        ["combined_score", "f1_macro_mean", "accuracy_mean"], ascending=False
    ).reset_index(drop=True)
    comparison.to_csv(REPORT_DIR / "classifier_comparison.csv", index=False)

    selected_name = str(comparison.loc[0, "model"])
    selected_model = candidates[selected_name]
    print(f"\nSelected using training-only CV: {selected_name}")

    # The held-out test partition is used only once, after model selection.
    selected_model.fit(X_train, y_train)
    predictions = selected_model.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_macro": float(precision_score(y_test, predictions, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, predictions, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
    }
    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    labels = list(selected_model.classes_)
    cm = confusion_matrix(y_test, predictions, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(
        REPORT_DIR / "confusion_matrix.csv", index=True
    )

    # Refit selected classifier on all eligible rows for the application.
    selected_model.fit(X, y)
    joblib.dump(selected_model, MODEL_DIR / "crop_model.joblib")

    print("\n=== FINAL HELD-OUT CLASSIFICATION RESULTS ===")
    print("Selected model:", selected_name)
    print(json.dumps(metrics, indent=2))
    print(classification_report(y_test, predictions, zero_division=0))

    # Yield model: preserve the previous app's expected artifact and metrics.
    X_yield = yield_df[NUMERIC_FEATURES + [CROP_TARGET]].copy()
    y_yield = yield_df[YIELD_TARGET].astype(float).copy()
    X_y_train, X_y_test, y_y_train, y_y_test = train_test_split(
        X_yield, y_yield, test_size=args.test_size, random_state=args.random_state
    )
    yield_model = make_yield_pipeline(args.random_state)
    yield_model.fit(X_y_train, y_y_train)
    yield_predictions = yield_model.predict(X_y_test)
    yield_metrics = {
        "mae": float(mean_absolute_error(y_y_test, yield_predictions)),
        "rmse": float(math.sqrt(mean_squared_error(y_y_test, yield_predictions))),
        "r2": float(r2_score(y_y_test, yield_predictions)),
        "test_rows": int(len(y_y_test)),
        "yield_min": float(yield_df[YIELD_TARGET].min()),
        "yield_max": float(yield_df[YIELD_TARGET].max()),
    }
    yield_model.fit(X_yield, y_yield)
    joblib.dump(yield_model, MODEL_DIR / "yield_model.joblib")

    payload = {
        "dataset": str(args.data),
        "usable_classification_rows": int(len(classification_df)),
        "usable_yield_rows": int(len(yield_df)),
        "crop_classes": int(classification_df[CROP_TARGET].nunique()),
        "selected_classifier": selected_name,
        "classification": metrics,
        "classification_report": report,
        "cross_validation": comparison.to_dict(orient="records"),
        "yield_regression": yield_metrics,
        "data_source_counts": {str(k): int(v) for k, v in source_counts.items()},
        "methodology": {
            "classification_split": f"stratified {1-args.test_size:.0%}/{args.test_size:.0%} train/test",
            "classification_cross_validation": f"{args.cv_folds}-fold StratifiedKFold on training partition only",
            "classifier_features": NUMERIC_FEATURES,
            "training_source": ORIGINAL_SOURCE,
            "synthetic_and_estimated_rows_excluded": True,
            "selection_metric": "equal-weight mean of accuracy, macro precision, macro recall and macro F1 in CV",
            "test_set_used_for_model_selection": False,
        },
    }
    with (REPORT_DIR / "model_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay
        fig, ax = plt.subplots(figsize=(max(12, len(labels) * .30), max(10, len(labels) * .28)))
        ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels).plot(
            ax=ax, xticks_rotation=90, colorbar=False, cmap="Greens", values_format="d"
        )
        ax.set_title(f"Confusion Matrix — {selected_name}")
        fig.tight_layout()
        fig.savefig(REPORT_DIR / "confusion_matrix.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
    except ImportError:
        print("Matplotlib unavailable; confusion_matrix.csv is still saved.")

    print("\n=== YIELD REGRESSION RESULTS ===")
    print(json.dumps(yield_metrics, indent=2))
    print("\nSaved:")
    print(MODEL_DIR / "crop_model.joblib")
    print(MODEL_DIR / "yield_model.joblib")
    print(REPORT_DIR / "model_metrics.json")
    print(REPORT_DIR / "classifier_comparison.csv")
    print(REPORT_DIR / "confusion_matrix.csv")
    print(REPORT_DIR / "confusion_matrix.png")
    print("\nTraining completed. Compare the measured held-out results with your previous baseline.")


if __name__ == "__main__":
    main()
