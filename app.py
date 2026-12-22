from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
DATA_CANDIDATES = [
    BASE_DIR / "data" / "crop_recommendation_36_indian_regions_no_duplicates.csv",
    BASE_DIR / "data" / "crop_recommendation_with_8_union_territories.csv",
    BASE_DIR / "data" / "crop_recommendation_cleaned.csv",
    BASE_DIR / "data" / "crop_recommendation_with_30_additional_crops.csv",
    BASE_DIR / "crop_recommendation_36_indian_regions_no_duplicates.csv",
    BASE_DIR / "crop_recommendation_with_8_union_territories.csv",
]
CROP_MODEL_PATH = MODEL_DIR / "crop_model.joblib"
YIELD_MODEL_PATH = MODEL_DIR / "yield_model.joblib"
METRICS_PATH = REPORT_DIR / "model_metrics.json"
CONFUSION_PATH = REPORT_DIR / "confusion_matrix.csv"
CONFUSION_IMAGE = REPORT_DIR / "confusion_matrix.png"

NUMERIC_FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
YIELD_FEATURES = NUMERIC_FEATURES + ["label"]
SEASONS = ["Spring", "Summer", "Rainy", "Winter"]

# Exact 28 States + 8 Union Territories listed in the supplied project README.
INDIAN_REGIONS = [
    "Andaman and Nicobar Islands", "Andhra Pradesh", "Arunachal Pradesh",
    "Assam", "Bihar", "Chandigarh", "Chhattisgarh",
    "Dadra and Nagar Haveli and Daman and Diu", "Delhi", "Goa", "Gujarat",
    "Haryana", "Himachal Pradesh", "Jammu & Kashmir", "Jharkhand",
    "Karnataka", "Kerala", "Ladakh", "Lakshadweep", "Madhya Pradesh",
    "Maharashtra", "Manipur", "Meghalaya", "Mizoram", "Nagaland", "Odisha",
    "Puducherry", "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana",
    "Tripura", "Uttar Pradesh", "Uttarakhand", "West Bengal",
]

st.set_page_config(
    page_title="Intelligent Crop Recommendation",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Public Sans', system-ui, sans-serif; }
.block-container { max-width: 1320px; padding-top: 1.4rem; padding-bottom: 2rem; }
.hero { background: linear-gradient(115deg,#17452e,#347a45); color:#fff; padding:1.5rem 1.7rem;
        border-radius:16px; margin-bottom:1rem; }
.hero h1 { color:#fff; margin:0 0 .35rem; font-size:clamp(1.55rem,3vw,2.35rem); }
.hero p { color:#e2f0e5; margin:0; }
.kpi { background:var(--secondary-background-color); border:1px solid rgba(120,140,120,.25);
       border-left:4px solid #d69e2e; border-radius:12px; padding:.85rem 1rem; min-height:86px; }
.kpi strong { display:block; font-size:1.55rem; line-height:1.3; }
.kpi span { color:var(--text-color); opacity:.72; font-size:.82rem; }
div[data-testid="stVerticalBlockBorderWrapper"] { border-radius:13px; }
button:focus-visible, [role="slider"]:focus-visible { outline:3px solid #d69e2e !important; outline-offset:2px; }
@media(max-width:640px){ .block-container{padding-left:1rem;padding-right:1rem;} .hero{padding:1.1rem;} }
</style>
""", unsafe_allow_html=True)


def pretty(value: str) -> str:
    return str(value).replace("_", " ").title()


def first_existing_data() -> Path | None:
    return next((path for path in DATA_CANDIDATES if path.exists()), None)


@st.cache_resource(show_spinner="Loading trained models…")
def load_models():
    if not CROP_MODEL_PATH.exists() or not YIELD_MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model files are missing. Run `python train_model.py` after placing the CSV in data/."
        )
    return joblib.load(CROP_MODEL_PATH), joblib.load(YIELD_MODEL_PATH)


@st.cache_data(show_spinner="Loading dataset…")
def load_dataset(path_string: str) -> pd.DataFrame:
    return pd.read_csv(path_string)


@st.cache_data(show_spinner="Loading evaluation report…")
def load_metrics():
    if METRICS_PATH.exists():
        with METRICS_PATH.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    return None


st.markdown(
    '<div class="hero"><h1>🌱 Intelligent Crop Recommendation System</h1>'
    '<p>Evidence-based crop classification using soil nutrient and weather measurements.</p></div>',
    unsafe_allow_html=True,
)

data_path = first_existing_data()
data = None
if data_path:
    try:
        data = load_dataset(str(data_path))
    except Exception as exc:
        st.error(f"Could not read dataset `{data_path.name}`: {exc}")

try:
    crop_model, yield_model = load_models()
except Exception as exc:
    st.error(str(exc))
    st.info(
        "Required input file: your real crop CSV. Place it inside the project's `data` folder. "
        "No sample or fabricated training dataset is included."
    )
    st.stop()

metrics = load_metrics()
n_rows = f"{len(data):,}" if data is not None else "Not loaded"
n_crops = str(len(getattr(crop_model, "classes_", [])))
source_share = "Not available"
if data is not None and "data_source" in data.columns:
    original_mask = data["data_source"].astype(str).str.lower().eq("original_dataset")
    source_share = f"{original_mask.mean():.0%} original"

k1, k2, k3, k4 = st.columns(4)
for col, value, label in [
    (k1, n_rows, "Dataset rows"),
    (k2, "36", "Indian States / UTs"),
    (k3, n_crops, "Crop classes"),
    (k4, source_share, "Original-source share"),
]:
    with col:
        st.markdown(f'<div class="kpi"><strong>{value}</strong><span>{label}</span></div>', unsafe_allow_html=True)

tab_recommend, tab_guidance, tab_dashboard, tab_evaluation, tab_about = st.tabs(
    ["🌾 Recommend Crop", "📘 Crop Guidance", "📊 Data Dashboard", "🧪 Model Evaluation", "ℹ️ About"]
)

with tab_recommend:
    left, right = st.columns([0.95, 1.05], gap="large")
    with left:
        with st.form("recommendation_form"):
            with st.container(border=True):
                st.subheader("1. Soil measurements")
                a, b = st.columns(2)
                n_value = a.number_input("Nitrogen (N)", min_value=0.0, max_value=300.0, value=90.0, step=1.0)
                p_value = b.number_input("Phosphorus (P)", min_value=0.0, max_value=300.0, value=40.0, step=1.0)
                k_value = a.number_input("Potassium (K)", min_value=0.0, max_value=400.0, value=40.0, step=1.0)
                ph_value = b.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.5, step=0.1)
                st.caption("Enter values from a soil test. Units should match those used by the training dataset.")
            with st.container(border=True):
                st.subheader("2. Weather measurements")
                c, d = st.columns(2)
                temp_value = c.number_input("Temperature (°C)", min_value=-10.0, max_value=60.0, value=25.0, step=0.5)
                humidity_value = d.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=70.0, step=1.0)
                rainfall_value = st.number_input("Rainfall (mm)", min_value=0.0, max_value=5000.0, value=100.0, step=5.0)
            with st.container(border=True):
                st.subheader("3. Region and season context")
                e, f = st.columns(2)
                region = e.selectbox("Indian State / UT", INDIAN_REGIONS, index=INDIAN_REGIONS.index("Tamil Nadu"))
                season = f.selectbox("Season category", SEASONS, index=2)
                st.caption(
                    "Region and season are recorded as user context. The reference paper's crop model uses seven "
                    "numeric inputs; region and season are not model predictors."
                )
            submitted = st.form_submit_button("Get crop recommendation", type="primary", use_container_width=True)

    with right:
        if not submitted:
            with st.container(border=True):
                st.subheader("Your recommendation will appear here")
                st.write("Enter soil and weather measurements, choose your region and season, then submit.")
                st.info("The model uses the seven measured soil and weather features specified in the reference paper.")
        else:
            input_values = {
                "N": n_value, "P": p_value, "K": k_value, "temperature": temp_value,
                "humidity": humidity_value, "ph": ph_value, "rainfall": rainfall_value,
            }
            sample = pd.DataFrame([input_values], columns=NUMERIC_FEATURES)
            try:
                with st.spinner("Analysing soil and weather conditions…"):
                    probabilities = crop_model.predict_proba(sample)[0]
                    classes = list(crop_model.classes_)
                    ranked = (
                        pd.DataFrame({"crop": classes, "probability": probabilities})
                        .sort_values("probability", ascending=False)
                        .head(3)
                        .reset_index(drop=True)
                    )
                    recommended_crop = str(ranked.loc[0, "crop"])
                    yield_input = pd.DataFrame([{**input_values, "label": recommended_crop}], columns=YIELD_FEATURES)
                    predicted_yield = float(yield_model.predict(yield_input)[0])
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
                st.stop()

            with st.container(border=True):
                st.caption(f"Best model match · {region} · {season}")
                st.header(f"🌱 {pretty(recommended_crop)}")
                m1, m2 = st.columns(2)
                m1.metric("Predicted class probability", f"{ranked.loc[0, 'probability']:.1%}")
                m2.metric("Estimated yield", f"{predicted_yield:.2f} tonnes/ha")
                st.caption(
                    "Probability is the classifier's estimated class probability, not a guarantee of success "
                    "or necessarily a calibrated measure of real-world suitability."
                )
                if ranked.loc[0, "probability"] < 0.50:
                    st.warning("The top class probability is below 50%. Treat this result as uncertain.")
                if predicted_yield < 0:
                    st.warning("The regression model returned a negative yield estimate. Do not interpret it as a valid yield.")

            with st.container(border=True):
                st.subheader("Top 3 crop matches")
                for row in ranked.itertuples(index=False):
                    st.write(f"**{pretty(row.crop)}** — {row.probability:.1%}")
                    st.progress(float(row.probability))

            with st.container(border=True):
                st.subheader("Entered soil and weather profile")
                st.dataframe(
                    pd.DataFrame(
                        {"Measurement": ["Nitrogen (N)", "Phosphorus (P)", "Potassium (K)", "pH",
                                         "Temperature (°C)", "Humidity (%)", "Rainfall (mm)"],
                         "Entered value": [n_value, p_value, k_value, ph_value, temp_value, humidity_value, rainfall_value]}
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            st.warning(
                "This is an educational ML estimate. The dataset contains synthetic regional assignments; "
                "the selected State/UT does not make this prediction region-specific. Validate with local "
                "agricultural experts and measured soil/weather data."
            )

with tab_guidance:
    st.subheader("Crop guidance")
    if data is None or "label" not in data.columns:
        st.info("Place the project CSV in the data folder to view crop profiles.")
    else:
        crop_options = sorted(data["label"].dropna().astype(str).unique())
        selected_crop = st.selectbox("Choose a crop to explore", crop_options, format_func=pretty, key="guidance_crop")
        crop_rows = data[data["label"].astype(str) == selected_crop]
        profile_cols = [c for c in NUMERIC_FEATURES + ["yield_tonnes_per_ha"] if c in crop_rows.columns]
        if profile_cols:
            summary = crop_rows[profile_cols].apply(pd.to_numeric, errors="coerce").agg(["mean", "min", "max"]).T.round(2)
            summary.columns = ["Average", "Minimum", "Maximum"]
            st.dataframe(summary, use_container_width=True)
            st.caption(f"Descriptive statistics from {len(crop_rows):,} dataset rows. These are not universal agronomic thresholds.")
        if "season" in crop_rows.columns:
            st.write("Season labels in the supplied dataset")
            st.bar_chart(crop_rows["season"].value_counts())

with tab_dashboard:
    if data is None:
        st.info("Dataset file was not found. Add your real CSV under `data/` to enable data exploration.")
    else:
        st.subheader("Dataset overview")
        if "label" in data.columns:
            c1, c2 = st.columns(2)
            with c1:
                st.write("Records by crop")
                st.bar_chart(data["label"].value_counts())
            with c2:
                st.write("Records by State / UT (where available)")
                if "state" in data.columns:
                    st.bar_chart(data["state"].value_counts())
                else:
                    st.info("The CSV does not contain a `state` column.")
        if "data_source" in data.columns:
            st.write("Data provenance")
            st.bar_chart(data["data_source"].fillna("unknown").value_counts())
            st.caption(
                "Synthetic regional assignments are not verified local agricultural observations. "
                "The training script excludes rows marked synthetic_region_assignment."
            )
        numeric_columns = [c for c in NUMERIC_FEATURES + ["yield_tonnes_per_ha"] if c in data.columns]
        if numeric_columns:
            st.write("Numeric feature distributions")
            chosen_feature = st.selectbox("Select a measurement", numeric_columns, key="dashboard_feature")
            st.line_chart(pd.to_numeric(data[chosen_feature], errors="coerce").dropna().reset_index(drop=True))

with tab_evaluation:
    st.subheader("Measured model evaluation")
    if metrics is None:
        st.info("No evaluation report found. Run `python train_model.py` to generate actual test and cross-validation metrics.")
    else:
        crop_metrics = metrics.get("classification", {})
        yield_metrics = metrics.get("yield_regression", {})
        st.write("**Classification — held-out test set**")
        metric_cols = st.columns(4)
        for col, key, label in [
            (metric_cols[0], "accuracy", "Accuracy"),
            (metric_cols[1], "precision_macro", "Macro precision"),
            (metric_cols[2], "recall_macro", "Macro recall"),
            (metric_cols[3], "f1_macro", "Macro F1"),
        ]:
            val = crop_metrics.get(key)
            col.metric(label, f"{val:.3f}" if isinstance(val, (int, float)) else "n/a")
        st.write("**Five-fold stratified cross-validation**")
        cv_table = metrics.get("cross_validation", [])
        if cv_table:
            st.dataframe(pd.DataFrame(cv_table), use_container_width=True, hide_index=True)
        st.write("**Yield regression — held-out test set**")
        y1, y2, y3 = st.columns(3)
        y1.metric("MAE (tonnes/ha)", f"{yield_metrics.get('mae', float('nan')):.3f}")
        y2.metric("RMSE (tonnes/ha)", f"{yield_metrics.get('rmse', float('nan')):.3f}")
        y3.metric("R²", f"{yield_metrics.get('r2', float('nan')):.3f}")
        if CONFUSION_IMAGE.exists():
            st.write("Confusion matrix")
            st.image(str(CONFUSION_IMAGE), use_container_width=True)
        elif CONFUSION_PATH.exists():
            st.dataframe(pd.read_csv(CONFUSION_PATH, index_col=0), use_container_width=True)
        st.caption(f"Selected classifier: {metrics.get('selected_classifier', 'not recorded')}")

with tab_about:
    st.subheader("Project methodology")
    st.markdown("""
    1. Load and validate the supplied crop dataset.
    2. Remove exact duplicate observations.
    3. Exclude rows explicitly marked as synthetic regional assignments from model training.
    4. Train and compare Random Forest, linear SVM and KNN classifiers.
    5. Use five-fold stratified cross-validation on the training partition and a separate held-out test set.
    6. Train a Random Forest yield regressor using the seven measurements plus the recommended crop label.
    """)
    st.subheader("Important limitations")
    st.markdown("""
    - The reference paper specifies seven numeric predictors. State and season are shown as context, not model inputs.
    - The supplied project README warns that some regional records are synthetic; these are excluded from training.
    - Four season names are retained from the project dataset, but the season-to-agricultural-calendar mapping has not been independently validated.
    - No live weather API, satellite feed, IoT sensor, fertilizer prescription or soil laboratory integration is included.
    - Yield estimates are only as reliable as the supplied yield labels and data coverage.
    - Predictions are educational decision support, not guaranteed agricultural advice.
    """)
    st.caption("Built with Python, Pandas, Scikit-learn, Joblib and Streamlit.")
