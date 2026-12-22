from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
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
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = BASE_DIR / "data"/"crop_recommendation_79_classes.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

NUMERIC_FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
CROP_TARGET = "label"
YIELD_TARGET = "yield_tonnes_per_ha"


def parse_args():
    parser = argparse.ArgumentParser(description="Train and evaluate crop classification and yield regression models.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to the input CSV dataset.")
    parser.add_argument("--test-size", type=float, default=0.20, help="Held-out test fraction (default: 0.20).")
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def load_and_validate(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Place your actual CSV in the project's data/ folder or pass --data <csv-path>."
        )
    df = pd.read_csv(path)
    required = NUMERIC_FEATURES + [CROP_TARGET, YIELD_TARGET]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    for column in NUMERIC_FEATURES + [YIELD_TARGET]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df[CROP_TARGET] = df[CROP_TARGET].astype("string").str.strip()
    df = df.dropna(subset=required).copy()
    df = df[df[CROP_TARGET].ne("")].copy()

    # The README explicitly identifies these as synthetic regional assignments.
    # Do not let duplicated source measurements acquire false regional meaning.
    if "data_source" in df.columns:
        source = df["data_source"].astype(str).str.strip().str.lower()
        original = source.eq("original_dataset")
        if original.any():
            before = len(df)
            df = df.loc[original].copy()
            print(f"Excluded {before - len(df):,} rows not marked original_dataset.")
        else:
            raise ValueError(
                "A data_source column exists, but no rows are marked 'original_dataset'. "
                "Training on synthetic regional assignments is disabled by design."
            )

    # Deduplicate using the actual predictors and corresponding targets.
    # state/season metadata are intentionally excluded because the reference
    # paper's classifier uses seven measured numeric predictors only.
    crop_dedupe_cols = NUMERIC_FEATURES + [CROP_TARGET]
    df = df.drop_duplicates(subset=crop_dedupe_cols, keep="first")
    if df.empty:
        raise ValueError("No usable observations remain after validation and duplicate removal.")

    counts = df[CROP_TARGET].value_counts()
    if len(counts) < 2:
        raise ValueError("At least two crop classes are required.")
    if int(counts.min()) < 6:
        raise ValueError(
            "Every crop class must have at least 6 unique original observations "
            "for a stratified train/test split and 5-fold CV. Low-count classes: "
            f"{counts[counts < 6].to_dict()}"
        )
    print(f"Usable unique original observations: {len(df):,}")
    print(f"Crop classes: {df[CROP_TARGET].nunique()}")
    print("Rows per crop (minimum / median / maximum):",
          int(counts.min()), int(counts.median()), int(counts.max()))
    return df


def make_numeric_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def classifier_candidates():
    # Hyperparameters follow Table 1 on page 4 of the supplied reference paper.
    return {
        "Random Forest": Pipeline([
            ("preprocessor", make_numeric_preprocessor()),
            ("model", RandomForestClassifier(
                n_estimators=50,
                max_depth=5,
                min_samples_split=14,
                min_samples_leaf=10,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1,
            )),
        ]),
        "SVM": Pipeline([
            ("preprocessor", make_numeric_preprocessor()),
            ("model", SVC(kernel="linear", C=0.05, probability=True, random_state=42)),
        ]),
        "KNN": Pipeline([
            ("preprocessor", make_numeric_preprocessor()),
            ("model", KNeighborsClassifier(n_neighbors=13, weights="uniform")),
        ]),
    }


def make_yield_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), NUMERIC_FEATURES),
            ("crop", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
            ]), [CROP_TARGET]),
        ],
        remainder="drop",
    )
    # Crop identity is included as a yield predictor: the app supplies the
    # classifier's recommended crop to this separate regression model.
    from sklearn.preprocessing import OneHotEncoder
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), NUMERIC_FEATURES),
            ("crop", OneHotEncoder(handle_unknown="ignore"), [CROP_TARGET]),
        ],
        remainder="drop",
    )
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )),
    ])


def main():
    args = parse_args()
    if not 0.1 <= args.test_size <= 0.4:
        raise ValueError("--test-size must be between 0.10 and 0.40.")

    df = load_and_validate(args.data)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    X = df[NUMERIC_FEATURES].copy()
    y = df[CROP_TARGET].astype(str).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )

    min_train_class = int(y_train.value_counts().min())
    if min_train_class < 5:
        raise ValueError("At least 5 training observations per crop are needed for 5-fold stratified CV.")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.random_state)
    scoring = {
        "accuracy": "accuracy",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
        "f1_macro": "f1_macro",
    }

    cv_rows = []
    fitted_models = {}
    print("\n=== CLASSIFICATION: 5-FOLD STRATIFIED CV ON TRAINING PARTITION ===")
    for name, estimator in classifier_candidates().items():
        scores = cross_validate(
            estimator, X_train, y_train, cv=cv, scoring=scoring,
            n_jobs=-1, return_train_score=False, error_score="raise"
        )
        row = {"model": name}
        for metric in scoring:
            values = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values, ddof=1))
        cv_rows.append(row)
        fitted_models[name] = estimator
        print(
            f"{name}: accuracy={row['accuracy_mean']:.4f}, "
            f"precision={row['precision_macro_mean']:.4f}, "
            f"recall={row['recall_macro_mean']:.4f}, "
            f"F1={row['f1_macro_mean']:.4f}"
        )

    cv_table = pd.DataFrame(cv_rows).sort_values(
        ["f1_macro_mean", "accuracy_mean"], ascending=False
    ).reset_index(drop=True)
    selected_name = str(cv_table.loc[0, "model"])
    selected_model = fitted_models[selected_name]
    selected_model.fit(X_train, y_train)
    predictions = selected_model.predict(X_test)
    crop_metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_macro": float(precision_score(y_test, predictions, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, predictions, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
    }
    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    labels = list(selected_model.classes_)
    cm = confusion_matrix(y_test, predictions, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(REPORT_DIR / "confusion_matrix.csv")

    # Refit the selected classifier on all eligible observations for deployment,
    # after the held-out test evaluation has been recorded.
    selected_model.fit(X, y)
    joblib.dump(selected_model, MODEL_DIR / "crop_model.joblib")

    print("\n=== HELD-OUT CLASSIFICATION TEST ===")
    print(f"Selected model by training-CV macro F1: {selected_name}")
    print(json.dumps(crop_metrics, indent=2))
    print(classification_report(y_test, predictions, zero_division=0))

    # Yield prediction uses measured numeric features + crop identity.
    yield_df = df.dropna(subset=NUMERIC_FEATURES + [CROP_TARGET, YIELD_TARGET]).copy()
    # Remove duplicate rows for the regression task as well.
    yield_df = yield_df.drop_duplicates(subset=NUMERIC_FEATURES + [CROP_TARGET, YIELD_TARGET])
    X_yield = yield_df[NUMERIC_FEATURES + [CROP_TARGET]].copy()
    y_yield = yield_df[YIELD_TARGET].astype(float).copy()
    X_y_train, X_y_test, y_y_train, y_y_test = train_test_split(
        X_yield, y_yield, test_size=args.test_size, random_state=args.random_state
    )
    yield_model = make_yield_pipeline()
    yield_model.fit(X_y_train, y_y_train)
    yield_predictions = yield_model.predict(X_y_test)
    rmse = math.sqrt(mean_squared_error(y_y_test, yield_predictions))
    yield_metrics = {
        "mae": float(mean_absolute_error(y_y_test, yield_predictions)),
        "rmse": float(rmse),
        "r2": float(r2_score(y_y_test, yield_predictions)) if len(y_y_test) > 1 else None,
    }
    yield_model.fit(X_yield, y_yield)
    joblib.dump(yield_model, MODEL_DIR / "yield_model.joblib")

    metrics_payload = {
        "dataset": str(args.data),
        "usable_unique_original_rows": int(len(df)),
        "crop_classes": int(df[CROP_TARGET].nunique()),
        "selected_classifier": selected_name,
        "classification": crop_metrics,
        "classification_report": report,
        "cross_validation": cv_table.round(6).to_dict(orient="records"),
        "yield_regression": yield_metrics,
        "methodology": {
            "split": f"stratified {1-args.test_size:.0%}/{args.test_size:.0%} train/test for classification",
            "cross_validation": "5-fold StratifiedKFold on training partition only",
            "classifier_features": NUMERIC_FEATURES,
            "yield_features": NUMERIC_FEATURES + [CROP_TARGET],
            "synthetic_region_rows_excluded": True,
            "exact_duplicates_removed": True,
        },
    }
    with (REPORT_DIR / "model_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics_payload, handle, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay
        fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.42), max(7, len(labels) * 0.38)))
        ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels).plot(
            ax=ax, xticks_rotation=90, colorbar=False, cmap="Greens"
        )
        ax.set_title(f"Confusion Matrix — {selected_name}")
        fig.tight_layout()
        fig.savefig(REPORT_DIR / "confusion_matrix.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
    except ImportError:
        print("matplotlib is not installed; CSV confusion matrix was saved instead.")

    print("\n=== HELD-OUT YIELD REGRESSION TEST ===")
    print(json.dumps(yield_metrics, indent=2))
    print("\nSaved:")
    print(f"  {MODEL_DIR / 'crop_model.joblib'}")
    print(f"  {MODEL_DIR / 'yield_model.joblib'}")
    print(f"  {REPORT_DIR / 'model_metrics.json'}")
    print(f"  {REPORT_DIR / 'confusion_matrix.csv'}")


if __name__ == "__main__":
    main()
