# app/app.py

import os
import sys
import warnings
warnings.filterwarnings('ignore')

# Add project root to path so src imports work
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import joblib
import streamlit as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.pipeline import KerasDNNClassifier  # needed to unpickle models

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Constants ─────────────────────────────────────────────────────────────────
MODEL_DIR   = os.path.join(os.path.dirname(os.path.dirname(
                  os.path.abspath(__file__))), "models")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(
                  os.path.abspath(__file__))), "results")

DATASET_INFO = {
    "pima": {
        "label"      : "PIMA Indians",
        "population" : "Female Native American, age ≥ 21",
        "n_features" : 8,
        "color"      : "#4A90D9"
    },
    "frankfurt": {
        "label"      : "Frankfurt (UCI)",
        "population" : "European cohort, mixed gender",
        "n_features" : 10,
        "color"      : "#E8A838"
    },
    "brfss": {
        "label"      : "CDC BRFSS",
        "population" : "General US adult population",
        "n_features" : 21,
        "color"      : "#5CB85C"
    }
}

# Feature descriptions for user-friendly labels
FEATURE_LABELS = {
    # PIMA
    "Pregnancies"            : "Number of Pregnancies",
    "Glucose"                : "Plasma Glucose (mg/dL)",
    "BloodPressure"          : "Diastolic Blood Pressure (mm Hg)",
    "SkinThickness"          : "Triceps Skin Fold Thickness (mm)",
    "Insulin"                : "2-Hour Serum Insulin (μU/mL)",
    "BMI"                    : "Body Mass Index (kg/m²)",
    "DiabetesPedigreeFunction": "Diabetes Pedigree Function",
    "Age"                    : "Age (years)",
    # FRANKFURT
    "AGE"                    : "Age (years)",
    "SEX"                    : "Sex (1=Male, 2=Female)",
    "BP"                     : "Blood Pressure",
    "S1"                     : "Total Cholesterol (S1)",
    "S2"                     : "LDL Cholesterol (S2)",
    "S3"                     : "HDL Cholesterol (S3)",
    "S4"                     : "Total/HDL Ratio (S4)",
    "S5"                     : "Log Serum Triglycerides (S5)",
    "S6"                     : "Blood Sugar Level (S6)",
    # BRFSS
    "HighBP"                 : "High Blood Pressure",
    "HighChol"               : "High Cholesterol",
    "CholCheck"              : "Cholesterol Check in 5 Years",
    "Smoker"                 : "Smoked ≥100 Cigarettes",
    "Stroke"                 : "History of Stroke",
    "HeartDiseaseorAttack"   : "Heart Disease or Attack",
    "PhysActivity"           : "Physical Activity (last 30 days)",
    "Fruits"                 : "Fruits Daily",
    "Veggies"                : "Vegetables Daily",
    "HvyAlcoholConsump"      : "Heavy Alcohol Consumption",
    "AnyHealthcare"          : "Any Healthcare Coverage",
    "NoDocbcCost"            : "No Doctor Due to Cost",
    "GenHlth"                : "General Health (1=Excellent→5=Poor)",
    "MentHlth"               : "Poor Mental Health Days (30)",
    "PhysHlth"               : "Poor Physical Health Days (30)",
    "DiffWalk"               : "Difficulty Walking",
    "Sex"                    : "Sex (0=Female, 1=Male)",
    "Education"              : "Education Level (1-6)",
    "Income"                 : "Income Level (1-8)",
}

# ── Load pipeline (cached) ────────────────────────────────────────────────────
@st.cache_resource
def load_bundle(dataset_name: str):
    path = os.path.join(MODEL_DIR, f"{dataset_name}_pipeline.pkl")
    return joblib.load(path)


# ── Feature input form ────────────────────────────────────────────────────────
def render_input_form(dataset_name: str, bundle: dict) -> np.ndarray:
    """Renders input sliders/number inputs and returns raw feature array."""
    features = bundle['feature_names']
    st.subheader("📋 Enter Patient Data")

    values = {}
    cols   = st.columns(2)

    # Default ranges per feature
    ranges = {
        # PIMA
        "Pregnancies"            : (0,   17,   3,    1),
        "Glucose"                : (0,  200,  120,   1),
        "BloodPressure"          : (0,  122,   70,   1),
        "SkinThickness"          : (0,  100,   20,   1),
        "Insulin"                : (0,  846,   80,   1),
        "BMI"                    : (10,  70,   25,   0.1),
        "DiabetesPedigreeFunction": (0.0, 2.5, 0.5, 0.01),
        "Age"                    : (1,  120,   33,   1),
        # FRANKFURT
        "AGE"                    : (1,  100,   50,   1),
        "SEX"                    : (1,    2,    1,   1),
        "BP"                     : (50, 200,   90,   1),
        "S1"                     : (50, 400,  180,   1),
        "S2"                     : (30, 300,  115,   1),
        "S3"                     : (20, 200,   80,   1),
        "S4"                     : (1,   10,    4,   0.1),
        "S5"                     : (3.0, 6.5,  4.6, 0.01),
        "S6"                     : (50, 200,   91,   1),
        # BRFSS binary
        "HighBP"                 : (0, 1, 0, 1),
        "HighChol"               : (0, 1, 0, 1),
        "CholCheck"              : (0, 1, 1, 1),
        "Smoker"                 : (0, 1, 0, 1),
        "Stroke"                 : (0, 1, 0, 1),
        "HeartDiseaseorAttack"   : (0, 1, 0, 1),
        "PhysActivity"           : (0, 1, 1, 1),
        "Fruits"                 : (0, 1, 1, 1),
        "Veggies"                : (0, 1, 1, 1),
        "HvyAlcoholConsump"      : (0, 1, 0, 1),
        "AnyHealthcare"          : (0, 1, 1, 1),
        "NoDocbcCost"            : (0, 1, 0, 1),
        "GenHlth"                : (1, 5, 3, 1),
        "MentHlth"               : (0, 30, 0, 1),
        "PhysHlth"               : (0, 30, 0, 1),
        "DiffWalk"               : (0, 1, 0, 1),
        "Sex"                    : (0, 1, 0, 1),
        "Age"                    : (1, 13, 5, 1),
        "Education"              : (1, 6, 4, 1),
        "Income"                 : (1, 8, 5, 1),
    }

    for i, feat in enumerate(features):
        col = cols[i % 2]
        label = FEATURE_LABELS.get(feat, feat)
        r = ranges.get(feat, (0, 100, 50, 1))
        with col:
            if r[3] == 1 and r[1] <= 1:
                # Binary feature → selectbox
                val = st.selectbox(label, options=[0, 1],
                                   index=int(r[2]),
                                   key=f"{dataset_name}_{feat}")
            elif r[3] < 1:
                val = st.number_input(label, min_value=float(r[0]),
                                      max_value=float(r[1]),
                                      value=float(r[2]),
                                      step=float(r[3]),
                                      key=f"{dataset_name}_{feat}")
            else:
                val = st.number_input(label, min_value=int(r[0]),
                                      max_value=int(r[1]),
                                      value=int(r[2]),
                                      step=int(r[3]),
                                      key=f"{dataset_name}_{feat}")
        values[feat] = val

    return np.array([values[f] for f in features]).reshape(1, -1)


# ── Preprocess input ──────────────────────────────────────────────────────────
def preprocess_input(dataset_name: str, bundle: dict,
                     raw: np.ndarray) -> np.ndarray:
    """Applies imputer → scaler → selector to raw input."""
    features   = bundle['feature_names']
    df_input   = pd.DataFrame(raw, columns=features)

    if dataset_name == "pima":
        zero_cols = ["Glucose", "BloodPressure", "SkinThickness",
                     "Insulin", "BMI"]
        df_input[zero_cols] = df_input[zero_cols].replace(0, np.nan)

    X_imp    = bundle['imputer'].transform(df_input)
    X_scaled = bundle['scaler'].transform(X_imp)
    X_sel    = bundle['selector'].transform(X_scaled)
    return X_sel


# ── SHAP plot for single instance ─────────────────────────────────────────────
def plot_shap_single(dataset_name: str, bundle: dict,
                     X_processed: np.ndarray) -> plt.Figure:
    import shap
    model         = bundle['model']
    feature_names = bundle['features_selected']
    predict_fn    = lambda x: model.predict_proba(x)[:, 1]

    # Use a small fixed background (50 zeros as neutral baseline)
    background    = np.zeros((50, X_processed.shape[1]))
    explainer     = shap.KernelExplainer(predict_fn, background)
    shap_vals     = explainer.shap_values(X_processed, nsamples=100)

    fig, ax = plt.subplots(figsize=(8, 4))
    colors  = ['#d32f2f' if v > 0 else '#1976d2' for v in shap_vals[0]]
    bars    = ax.barh(feature_names, shap_vals[0], color=colors)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel('SHAP value (positive = increases diabetes risk)')
    ax.set_title(f'SHAP Explanation — {dataset_name.upper()}')
    plt.tight_layout()
    return fig


# ── LIME plot for single instance ─────────────────────────────────────────────
def plot_lime_single(dataset_name: str, bundle: dict,
                     X_train_ref: np.ndarray,
                     X_processed: np.ndarray) -> plt.Figure:
    from lime.lime_tabular import LimeTabularExplainer
    model         = bundle['model']
    feature_names = bundle['features_selected']

    explainer = LimeTabularExplainer(
        training_data = X_train_ref,
        feature_names = feature_names,
        class_names   = ['No Diabetes', 'Diabetes'],
        mode          = 'classification',
        random_state  = 42
    )
    exp = explainer.explain_instance(
        data_row     = X_processed[0],
        predict_fn   = model.predict_proba,
        num_features = len(feature_names),
        num_samples  = 500
    )

    lime_list = exp.as_list()
    labels    = [x[0] for x in lime_list]
    weights   = [x[1] for x in lime_list]
    colors    = ['#d32f2f' if w > 0 else '#1976d2' for w in weights]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(labels[::-1], weights[::-1], color=colors[::-1])
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel('LIME weight (positive = increases diabetes risk)')
    ax.set_title(f'LIME Explanation — {dataset_name.upper()}')
    plt.tight_layout()
    return fig


# ── Get reference training data for LIME ─────────────────────────────────────
@st.cache_resource
def get_reference_data(dataset_name: str, _bundle: dict) -> np.ndarray:
    """Returns a small preprocessed reference set for LIME background."""
    from src.dataset_configs import get_config
    from imblearn.over_sampling import SMOTE
    from imblearn.under_sampling import RandomUnderSampler
    from sklearn.model_selection import train_test_split

    cfg = get_config(dataset_name)
    df  = pd.read_csv(cfg['path'], sep=cfg['sep'])

    if cfg['binarise_target']:
        median = df[cfg['target']].median()
        df[cfg['target']] = (df[cfg['target']] >= median).astype(int)

    X = df[cfg['features']].copy()
    y = df[cfg['target']].copy().astype(int)

    if dataset_name == "pima":
        zero_cols = ["Glucose", "BloodPressure", "SkinThickness",
                     "Insulin", "BMI"]
        X[zero_cols] = X[zero_cols].replace(0, np.nan)

    X_imp    = pd.DataFrame(bundle['imputer'].transform(X), columns=X.columns)
    X_scaled = pd.DataFrame(bundle['scaler'].transform(X_imp),
                            columns=X_imp.columns)

    if dataset_name == "brfss":
        rus = RandomUnderSampler(sampling_strategy=0.5, random_state=42)
        X_arr, y_arr = rus.fit_resample(X_scaled.values, y.values)
        X_scaled = pd.DataFrame(X_arr, columns=X_scaled.columns)
        y = pd.Series(y_arr)

    smote        = SMOTE(random_state=42)
    X_bal, y_bal = smote.fit_resample(X_scaled, y)
    X_sel        = bundle['selector'].transform(X_bal)

    X_train, _, _, _ = train_test_split(
        X_sel, y_bal, test_size=0.2, random_state=42, stratify=y_bal
    )
    # Return a small subset to keep app fast
    idx = np.random.RandomState(42).choice(len(X_train),
                                           size=min(200, len(X_train)),
                                           replace=False)
    return X_train[idx]


# ── Sidebar ───────────────────────────────────────────────────────────────────
def render_sidebar():
    st.sidebar.image("https://img.icons8.com/color/96/stethoscope.png",
                     width=60)
    st.sidebar.title("🩺 Diabetes Predictor")
    st.sidebar.markdown("**Multi-Dataset AI System**")
    st.sidebar.markdown("---")

    dataset_name = st.sidebar.selectbox(
        "Select Dataset / Population",
        options=list(DATASET_INFO.keys()),
        format_func=lambda x: DATASET_INFO[x]['label']
    )

    info = DATASET_INFO[dataset_name]
    st.sidebar.markdown(f"**Population:** {info['population']}")
    st.sidebar.markdown(f"**Features:** {info['n_features']}")
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Navigation",
        ["🔮 Predict", "📊 Explainability", "📈 Model Performance"]
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**Model:** 5-Learner Stacking Ensemble\n\n"
        "RF + SVC + XGBoost + LightGBM + DNN → LR Meta"
    )

    return dataset_name, page


# ── Predict page ──────────────────────────────────────────────────────────────
def render_predict_page(dataset_name: str, bundle: dict):
    st.title("🔮 Diabetes Risk Prediction")
    st.markdown(f"**Dataset:** {DATASET_INFO[dataset_name]['label']} — "
                f"{DATASET_INFO[dataset_name]['population']}")
    st.markdown("---")

    raw_input  = render_input_form(dataset_name, bundle)

    st.markdown("---")
    if st.button("🔍 Predict", type="primary", use_container_width=True):
        with st.spinner("Running prediction..."):
            X_proc = preprocess_input(dataset_name, bundle, raw_input)
            model  = bundle['model']
            prob   = model.predict_proba(X_proc)[0][1]
            pred   = int(prob >= 0.5)

        # ── Result display ────────────────────────────────────────────────────
        st.markdown("---")
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if pred == 1:
                st.error(f"## ⚠️ High Diabetes Risk\n"
                         f"### Probability: {prob:.1%}")
            else:
                st.success(f"## ✅ Low Diabetes Risk\n"
                           f"### Probability: {prob:.1%}")

            # Risk gauge bar
            st.markdown("**Risk Level:**")
            st.progress(float(prob))
            st.caption(f"{'🔴 High Risk' if prob > 0.7 else '🟡 Moderate Risk' if prob > 0.4 else '🟢 Low Risk'}"
                       f" — confidence: {max(prob, 1-prob):.1%}")

        st.markdown("---")
        st.info("💡 Tip: Go to **📊 Explainability** tab to see which features "
                "drove this prediction.")


# ── Explainability page ───────────────────────────────────────────────────────
def render_explainability_page(dataset_name: str, bundle: dict):
    st.title("📊 SHAP & LIME Explainability")
    st.markdown(f"**Dataset:** {DATASET_INFO[dataset_name]['label']}")
    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(
        ["🌍 Global SHAP", "🌍 Global LIME", "🔬 Single Instance"]
    )

    # ── Global SHAP ───────────────────────────────────────────────────────────
    with tab1:
        st.subheader("Global SHAP Feature Importance")
        shap_bar  = os.path.join(RESULTS_DIR, "figures",
                                 f"shap_bar_{dataset_name}.png")
        shap_summ = os.path.join(RESULTS_DIR, "figures",
                                 f"shap_summary_{dataset_name}.png")
        comp_plot = os.path.join(RESULTS_DIR, "figures",
                                 f"shap_lime_comparison_{dataset_name}.png")

        if os.path.exists(shap_bar):
            st.image(shap_bar,  caption="Mean |SHAP value| per feature",
                     use_column_width=True)
        if os.path.exists(shap_summ):
            st.image(shap_summ, caption="SHAP Summary (beeswarm)",
                     use_column_width=True)

        # Tau value
        tau_path = os.path.join(RESULTS_DIR, "tables",
                                "kendall_tau_summary.csv")
        if os.path.exists(tau_path):
            tau_df = pd.read_csv(tau_path)
            row    = tau_df[tau_df['Dataset'] == dataset_name.upper()]
            if not row.empty:
                tau = row['Kendall_tau'].values[0]
                agr = row['Agreement'].values[0]
                st.metric(
                    label=f"Kendall's τ (SHAP vs LIME agreement)",
                    value=f"{tau:.3f}",
                    delta=f"{agr} agreement"
                )

    # ── Global LIME ───────────────────────────────────────────────────────────
    with tab2:
        st.subheader("Global LIME Feature Importance")
        lime_bar = os.path.join(RESULTS_DIR, "figures",
                                f"lime_bar_{dataset_name}.png")
        if os.path.exists(lime_bar):
            st.image(lime_bar, caption="Mean |LIME weight| per feature",
                     use_column_width=True)
        if os.path.exists(comp_plot):
            st.image(comp_plot, caption="SHAP vs LIME Side-by-Side Comparison",
                     use_column_width=True)

        # Comparison table
        comp_csv = os.path.join(RESULTS_DIR, "tables",
                                f"shap_lime_comparison_{dataset_name}.csv")
        if os.path.exists(comp_csv):
            st.subheader("Feature Ranking Comparison")
            st.dataframe(pd.read_csv(comp_csv), use_container_width=True)

    # ── Single instance ───────────────────────────────────────────────────────
    with tab3:
        st.subheader("Explain a Single Prediction")
        st.markdown("Enter patient data and click **Explain** to see "
                    "instance-level SHAP and LIME explanations.")

        raw_input = render_input_form(dataset_name, bundle)

        if st.button("🔬 Explain This Instance", type="primary",
                     use_container_width=True):
            with st.spinner("Computing SHAP explanation..."):
                X_proc = preprocess_input(dataset_name, bundle, raw_input)
                fig_shap = plot_shap_single(dataset_name, bundle, X_proc)
                st.pyplot(fig_shap)

            with st.spinner("Computing LIME explanation..."):
                X_ref    = get_reference_data(dataset_name, bundle)
                fig_lime = plot_lime_single(dataset_name, bundle,
                                            X_ref, X_proc)
                st.pyplot(fig_lime)

            st.success("Red bars = features increasing diabetes risk | "
                       "Blue bars = features decreasing risk")


# ── Model performance page ────────────────────────────────────────────────────
def render_performance_page():
    st.title("📈 Model Performance")
    st.markdown("---")

    # Load results from saved pipelines
    rows = []
    for name in ["pima", "frankfurt", "brfss"]:
        path = os.path.join(MODEL_DIR, f"{name}_pipeline.pkl")
        if os.path.exists(path):
            bundle = load_bundle(name)
            r      = bundle.get('results', {})
            if r:
                rows.append({
                    "Dataset"   : DATASET_INFO[name]['label'],
                    "Population": DATASET_INFO[name]['population'],
                    "Accuracy"  : f"{r.get('accuracy', 0):.4f}",
                    "ROC-AUC"   : f"{r.get('auc', 0):.4f}",
                    "F1 (macro)": f"{r.get('f1', 0):.4f}",
                    "MCC"       : f"{r.get('mcc', 0):.4f}",
                })

    if rows:
        st.subheader("Cross-Dataset Performance Summary")
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

    # Cross-population heatmap
    heatmap = os.path.join(RESULTS_DIR, "figures",
                           "cross_population_heatmap.png")
    if os.path.exists(heatmap):
        st.markdown("---")
        st.subheader("Cross-Population SHAP Feature Rankings")
        st.image(heatmap, use_column_width=True)

    # Kendall tau summary
    tau_path = os.path.join(RESULTS_DIR, "tables",
                            "kendall_tau_summary.csv")
    if os.path.exists(tau_path):
        st.markdown("---")
        st.subheader("SHAP vs LIME Agreement (Kendall's τ)")
        st.dataframe(pd.read_csv(tau_path), use_container_width=True)

    # Biomarker consistency
    bio_path = os.path.join(RESULTS_DIR, "tables",
                            "cross_population_biomarkers.csv")
    if os.path.exists(bio_path):
        st.markdown("---")
        st.subheader("Cross-Population Biomarker SHAP Rankings")
        st.dataframe(pd.read_csv(bio_path), use_container_width=True)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    dataset_name, page = render_sidebar()

    try:
        bundle = load_bundle(dataset_name)
    except FileNotFoundError:
        st.error(f"Model not found for '{dataset_name}'. "
                 f"Please run `python -m src.pipeline` first.")
        st.stop()

    if page == "🔮 Predict":
        render_predict_page(dataset_name, bundle)
    elif page == "📊 Explainability":
        render_explainability_page(dataset_name, bundle)
    elif page == "📈 Model Performance":
        render_performance_page()


if __name__ == "__main__":
    main()