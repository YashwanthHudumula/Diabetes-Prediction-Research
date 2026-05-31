# src/explainability.py

from src.pipeline import KerasDNNClassifier  # needed to unpickle saved models

import os
import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import kendalltau

# SHAP
import shap

# LIME
from lime.lime_tabular import LimeTabularExplainer


# ── Output directories ────────────────────────────────────────────────────────
FIGURES_DIR = "/mnt/i/Diabetes/results/figures"
TABLES_DIR  = "/mnt/i/Diabetes/results/tables"
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(TABLES_DIR,  exist_ok=True)


# ── Load a saved pipeline ─────────────────────────────────────────────────────
def load_pipeline(dataset_name: str) -> dict:
    path = f"/mnt/i/Diabetes/models/{dataset_name}_pipeline.pkl"
    bundle = joblib.load(path)
    print(f"[{dataset_name}] Pipeline loaded from {path}")
    return bundle


# ── Reconstruct preprocessed test data ───────────────────────────────────────
def get_test_data(dataset_name: str, bundle: dict, n_background: int = 100):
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

    X_imp    = pd.DataFrame(bundle['imputer'].transform(X),
                            columns=X.columns)
    X_scaled = pd.DataFrame(bundle['scaler'].transform(X_imp),
                            columns=X_imp.columns)

    if dataset_name == "brfss":
        rus = RandomUnderSampler(sampling_strategy=0.5, random_state=42)
        X_arr, y_arr = rus.fit_resample(X_scaled.values, y.values)
        X_scaled = pd.DataFrame(X_arr, columns=X_scaled.columns)
        y = pd.Series(y_arr)

    smote        = SMOTE(random_state=42)
    X_bal, y_bal = smote.fit_resample(X_scaled, y)

    X_sel = bundle['selector'].transform(X_bal)

    X_train, X_test, y_train, y_test = train_test_split(
        X_sel, y_bal, test_size=0.2, random_state=42, stratify=y_bal
    )

    feature_names = bundle['features_selected']

    idx        = np.random.choice(len(X_train),
                                  size=min(n_background, len(X_train)),
                                  replace=False)
    background = X_train[idx]

    return X_train, X_test, y_test, y_bal, feature_names, background


# ── SHAP analysis ─────────────────────────────────────────────────────────────
def compute_shap(dataset_name: str, model, X_test: np.ndarray,
                 feature_names: list, background: np.ndarray) -> np.ndarray:
    print(f"[{dataset_name}] Computing SHAP values "
          f"(this may take a few minutes)...")

    predict_fn  = lambda x: model.predict_proba(x)[:, 1]
    explainer   = shap.KernelExplainer(predict_fn, background)

    n_explain   = min(100, len(X_test))
    idx         = np.random.choice(len(X_test), size=n_explain, replace=False)
    X_explain   = X_test[idx]

    shap_values = explainer.shap_values(X_explain, nsamples=100, l1_reg='aic')
    mean_shap   = np.abs(shap_values).mean(axis=0)

    # ── SHAP bar chart ────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    sorted_idx = np.argsort(mean_shap)[::-1]
    ax.barh(
        [feature_names[i] for i in sorted_idx[::-1]],
        mean_shap[sorted_idx[::-1]],
        color='steelblue'
    )
    ax.set_xlabel('Mean |SHAP value|')
    ax.set_title(f'SHAP Feature Importance — {dataset_name.upper()}')
    plt.tight_layout()
    path = f"{FIGURES_DIR}/shap_bar_{dataset_name}.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[{dataset_name}] SHAP bar chart saved → {path}")

    # ── SHAP beeswarm summary ─────────────────────────────────────────────────
    shap.summary_plot(
        shap_values, X_explain,
        feature_names=feature_names,
        show=False, plot_size=(8, 5)
    )
    path = f"{FIGURES_DIR}/shap_summary_{dataset_name}.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[{dataset_name}] SHAP summary plot saved → {path}")

    return mean_shap


# ── LIME analysis ─────────────────────────────────────────────────────────────
def compute_lime(dataset_name: str, model, X_train: np.ndarray,
                 X_test: np.ndarray, y_test: np.ndarray,
                 feature_names: list, n_samples: int = 50) -> np.ndarray:
    print(f"[{dataset_name}] Computing LIME values "
          f"({n_samples} samples)...")

    explainer = LimeTabularExplainer(
        training_data = X_train,
        feature_names = feature_names,
        class_names   = ['No Diabetes', 'Diabetes'],
        mode          = 'classification',
        random_state  = 42
    )

    n_features   = len(feature_names)
    lime_weights = np.zeros((n_samples, n_features))
    idx          = np.random.choice(len(X_test), size=n_samples, replace=False)

    for i, sample_idx in enumerate(idx):
        exp = explainer.explain_instance(
            data_row     = X_test[sample_idx],
            predict_fn   = model.predict_proba,
            num_features = n_features,
            num_samples  = 1000
        )
        weight_dict = dict(exp.as_list())
        for j, fname in enumerate(feature_names):
            for key, val in weight_dict.items():
                if fname in key:
                    lime_weights[i, j] = abs(val)
                    break

    mean_lime = lime_weights.mean(axis=0)

    # ── LIME bar chart ────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    sorted_idx = np.argsort(mean_lime)[::-1]
    ax.barh(
        [feature_names[i] for i in sorted_idx[::-1]],
        mean_lime[sorted_idx[::-1]],
        color='coral'
    )
    ax.set_xlabel('Mean |LIME weight|')
    ax.set_title(f'LIME Feature Importance — {dataset_name.upper()}')
    plt.tight_layout()
    path = f"{FIGURES_DIR}/lime_bar_{dataset_name}.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[{dataset_name}] LIME bar chart saved → {path}")

    return mean_lime


# ── Kendall's tau comparison ──────────────────────────────────────────────────
def compare_shap_lime(dataset_name: str, mean_shap: np.ndarray,
                      mean_lime: np.ndarray, feature_names: list) -> dict:
    shap_ranks = pd.Series(mean_shap, index=feature_names).rank(
        ascending=False).astype(int)
    lime_ranks = pd.Series(mean_lime, index=feature_names).rank(
        ascending=False).astype(int)

    tau, p_value = kendalltau(shap_ranks.values, lime_ranks.values)

    print(f"\n[{dataset_name}] ── SHAP vs LIME ─────────────────────")
    print(f"  Kendall's tau : {tau:.4f}")
    print(f"  p-value       : {p_value:.4f}")
    print(f"  Agreement     : "
          f"{'High' if tau > 0.7 else 'Moderate' if tau > 0.4 else 'Low'}")

    comparison_df = pd.DataFrame({
        'Feature'   : feature_names,
        'SHAP_score': mean_shap,
        'LIME_score': mean_lime,
        'SHAP_rank' : shap_ranks.values,
        'LIME_rank' : lime_ranks.values,
        'Rank_diff' : np.abs(shap_ranks.values - lime_ranks.values)
    }).sort_values('SHAP_rank')

    csv_path = f"{TABLES_DIR}/shap_lime_comparison_{dataset_name}.csv"
    comparison_df.to_csv(csv_path, index=False)
    print(f"[{dataset_name}] Comparison table saved → {csv_path}")

    # ── Side-by-side comparison plot ──────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    shap_sorted = comparison_df.sort_values('SHAP_rank')
    axes[0].barh(shap_sorted['Feature'][::-1],
                 shap_sorted['SHAP_score'][::-1], color='steelblue')
    axes[0].set_title(f'SHAP — {dataset_name.upper()}')
    axes[0].set_xlabel('Mean |SHAP value|')

    lime_sorted = comparison_df.sort_values('LIME_rank')
    axes[1].barh(lime_sorted['Feature'][::-1],
                 lime_sorted['LIME_score'][::-1], color='coral')
    axes[1].set_title(f'LIME — {dataset_name.upper()}')
    axes[1].set_xlabel('Mean |LIME weight|')

    fig.suptitle(
        f"SHAP vs LIME Feature Importance — {dataset_name.upper()}\n"
        f"Kendall's τ = {tau:.3f}  (p = {p_value:.3f})",
        fontsize=13, fontweight='bold'
    )
    plt.tight_layout()
    path = f"{FIGURES_DIR}/shap_lime_comparison_{dataset_name}.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[{dataset_name}] Comparison plot saved → {path}")

    return {
        'dataset'      : dataset_name,
        'tau'          : tau,
        'p_value'      : p_value,
        'comparison_df': comparison_df
    }


# ── Cross-population biomarker consistency ────────────────────────────────────
def cross_population_analysis(all_shap: dict):
    print("\n── Cross-Population Biomarker Consistency ───────────────")

    rows = []
    for dataset_name, mean_shap in all_shap.items():
        bundle        = load_pipeline(dataset_name)
        feature_names = bundle['features_selected']
        sorted_idx    = np.argsort(mean_shap)[::-1]
        for rank, idx in enumerate(sorted_idx, 1):
            rows.append({
                'dataset'   : dataset_name,
                'feature'   : feature_names[idx],
                'shap_rank' : rank,
                'shap_score': mean_shap[idx]
            })

    df = pd.DataFrame(rows)

    top3 = df[df['shap_rank'] <= 3].groupby(
        'feature')['dataset'].apply(list).reset_index()
    top3['n_datasets'] = top3['dataset'].apply(len)
    top3 = top3.sort_values('n_datasets', ascending=False)

    print("\nFeatures in top-3 SHAP across datasets:")
    print(top3.to_string(index=False))

    csv_path = f"{TABLES_DIR}/cross_population_biomarkers.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nFull ranking table saved → {csv_path}")

    # ── Heatmap ───────────────────────────────────────────────────────────────
    pivot = df.pivot(index='feature', columns='dataset', values='shap_rank')
    fig, ax = plt.subplots(figsize=(8, max(4, len(pivot) * 0.6)))
    sns.heatmap(
        pivot, annot=True, fmt='.0f', cmap='YlOrRd_r',
        linewidths=0.5, ax=ax,
        cbar_kws={'label': 'SHAP Rank (1 = most important)'}
    )
    ax.set_title('Cross-Population SHAP Feature Rankings\n'
                 '(Lower = more important)', fontweight='bold')
    plt.tight_layout()
    path = f"{FIGURES_DIR}/cross_population_heatmap.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Cross-population heatmap saved → {path}")

    return top3


# ── Kendall tau summary table ─────────────────────────────────────────────────
def save_tau_summary(tau_results: list):
    df = pd.DataFrame([{
        'Dataset'    : r['dataset'].upper(),
        'Kendall_tau': round(r['tau'], 4),
        'p_value'    : round(r['p_value'], 4),
        'Agreement'  : ('High'     if r['tau'] > 0.7
                        else 'Moderate' if r['tau'] > 0.4
                        else 'Low')
    } for r in tau_results])

    path = f"{TABLES_DIR}/kendall_tau_summary.csv"
    df.to_csv(path, index=False)

    print("\n── Kendall's Tau Summary ────────────────────────────────")
    print(df.to_string(index=False))
    print(f"\nSaved → {path}")


# ── Master runner ─────────────────────────────────────────────────────────────
def run_explainability(datasets: list = None):
    if datasets is None:
        datasets = ["pima", "frankfurt", "brfss"]

    np.random.seed(42)

    all_shap    = {}
    tau_results = []

    for dataset_name in datasets:
        print(f"\n{'='*55}")
        print(f" Explainability: {dataset_name.upper()}")
        print(f"{'='*55}")

        bundle = load_pipeline(dataset_name)
        model  = bundle['model']

        (X_train, X_test, y_test,
         y_bal, feature_names, background) = get_test_data(
            dataset_name, bundle, n_background=100
        )

        # SHAP
        mean_shap = compute_shap(
            dataset_name, model, X_test, feature_names, background
        )
        all_shap[dataset_name] = mean_shap

        # LIME
        n_lime    = 30 if dataset_name == "brfss" else 50
        mean_lime = compute_lime(
            dataset_name, model, X_train, X_test,
            y_test, feature_names, n_samples=n_lime
        )

        # Kendall's tau
        tau_result = compare_shap_lime(
            dataset_name, mean_shap, mean_lime, feature_names
        )
        tau_results.append(tau_result)

    # Summary table
    save_tau_summary(tau_results)

    # Cross-population analysis (Novelty #3)
    cross_population_analysis(all_shap)

    print("\n\n✓ Explainability analysis complete.")
    print(f"  Figures → {FIGURES_DIR}")
    print(f"  Tables  → {TABLES_DIR}")


if __name__ == "__main__":
    run_explainability()