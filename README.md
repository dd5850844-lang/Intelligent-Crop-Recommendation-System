# Intelligent Crop Recommendation and Yield Prediction System

## 1. Project scope

This project implements the core methodology in the supplied reference paper:
- Crop classification from seven measured inputs: N, P, K, temperature, humidity, pH and rainfall.
- Comparison of Random Forest, linear SVM and KNN.
- Five-fold stratified cross-validation on the training partition.
- Held-out test evaluation using accuracy, macro precision, macro recall and macro F1.
- A Random Forest yield regressor using the seven measurements plus the crop label.
- Streamlit user interface with recommendation, crop guidance, dataset dashboard and model evaluation.

The supplied project README identifies 36 Indian States/UTs and warns that some region rows are synthetic assignments. The app lists all 36 regions, but region and season are context fields only: the reference paper's crop classifier is trained on the seven numeric features. The training script excludes rows marked `synthetic_region_assignment` when a `data_source` column exists.

## 2. Folder structure

```text
Intelligent_Crop_Recommendation_System/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── project_report_outline.md
├── data/
│   └── YOUR_REAL_CROP_DATASET.csv
├── models/
│   ├── crop_model.joblib          # generated after training
│   └── yield_model.joblib         # generated after training
└── reports/
    ├── model_metrics.json         # generated after training
    ├── confusion_matrix.csv       # generated after training
    └── confusion_matrix.png      # generated if matplotlib is installed
```

The dataset and trained model binaries are not included because they were not among the uploaded files.

## 3. Dataset requirements

The CSV must contain these columns:

| Column | Purpose |
|---|---|
| `N` | Nitrogen |
| `P` | Phosphorus |
| `K` | Potassium |
| `temperature` | Temperature |
| `humidity` | Relative humidity |
| `ph` | Soil pH |
| `rainfall` | Rainfall |
| `label` | Crop class |
| `yield_tonnes_per_ha` | Yield target |

Optional metadata columns:
- `state`
- `season`
- `data_source`

If `data_source` exists, only rows marked `original_dataset` are used for training. Rows marked `synthetic_region_assignment` are excluded. This follows the warning in the supplied project README and avoids treating sampled region labels as measured regional evidence.

Place your actual CSV in `data/`. The default filename is:

`data/crop_recommendation_36_indian_regions_no_duplicates.csv`

If your filename differs, either rename it or pass the path with `--data`.

## 4. Windows installation

Open Command Prompt in this project folder:

```bat
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. Train models

```bat
python train_model.py
```

Or provide a custom CSV path:

```bat
python train_model.py --data "data\your_dataset.csv"
```

Training produces:
- `models/crop_model.joblib`
- `models/yield_model.joblib`
- `reports/model_metrics.json`
- `reports/confusion_matrix.csv`
- `reports/confusion_matrix.png` (if matplotlib is installed)

The script prints actual measured metrics. It does not force the Random Forest to win; it selects the classifier with the best mean macro-F1 from five-fold CV on the training partition. The held-out test set is evaluated separately.

## 6. Run Streamlit

```bat
streamlit run app.py
```

## 7. Sample input format

Use real values from your own soil test and weather source. Example values below are only a UI demonstration and are not a verified crop prescription:

| Input | Example |
|---|---:|
| N | 90 |
| P | 40 |
| K | 40 |
| Temperature | 25 °C |
| Humidity | 70% |
| pH | 6.5 |
| Rainfall | 100 mm |
| Region context | Tamil Nadu |
| Season context | Rainy |

The actual predicted crop, probability and yield must be read from the trained models after training; no sample result is hard-coded.

## 8. Model methodology

### Crop classifier
- Random Forest: 50 trees, max depth 5, min samples split 14, min samples leaf 10.
- SVM: linear kernel, C=0.05.
- KNN: 13 neighbours, uniform weights.
- Numeric features are imputed with training medians and standardized inside a Pipeline.
- Five-fold `StratifiedKFold` cross-validation runs only on the training partition.
- A stratified held-out test partition is kept separate for final metrics.
- Exact duplicate rows are removed before splitting.

### Yield regression
- Random Forest Regressor.
- Features: seven soil/weather values plus the crop label.
- Metrics: MAE, RMSE and R² on a held-out test partition.
- The app passes the classifier's recommended crop label to the yield model.

## 9. Limitations and interpretation

1. The reference paper reports 98% classification accuracy for its own experiment. That value is not copied into this project. Use the generated evaluation report for this dataset and training run.
2. The project dataset README states that synthetic region assignments are not verified region-specific agricultural observations. These rows are excluded from model training.
3. The selected region and season are displayed as context, not used as classifier features.
4. The four season names are preserved from the project materials. Their mapping to local agricultural calendars needs validation.
5. No live weather service, IoT device, satellite feed, fertilizer recommendation engine or laboratory soil sensor integration is implemented.
6. The yield model's quality depends on the validity and coverage of the supplied yield target.
7. Predictions are educational decision support, not guaranteed agricultural advice.

## 10. Troubleshooting

- **Dataset not found:** put the CSV in `data/` or use `--data`.
- **Missing columns:** verify exact spelling of the required dataset columns.
- **Too few samples per crop:** the training script requires at least six unique original rows per class to support the stratified holdout and five-fold CV.
- **No original rows:** if `data_source` exists but has no `original_dataset` rows, the script stops instead of silently training on synthetic region assignments.
- **Models not found in Streamlit:** run `python train_model.py` successfully first.
