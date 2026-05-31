# src/ablation.py
#
# Five ablation studies for the multi-dataset diabetes prediction paper:
#   1. Leave-one-learner-out  — does every base model contribute?
#   2. Meta-learner comparison — is Logistic Regression the best meta-learner?
#   3. passthrough=True vs False — validates the feature-leakage argument
#   4. LIME bootstrap stability  — mirrors the SHAP bootstrap already in the paper
#   5. Feature-selection k sensitivity — justifies k=8
#
# Usage (from the Diabetes/ project root):
#   python -m src.ablation --datasets pima frankfurt brfss --ablations all
#   python -m src.ablation --datasets pima --ablations loo meta
#
# Results are saved to:
#   results/tables/ablation_*.csv
#   results/figures/ablation_*.png

import argparse
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import kendalltau
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.impute import KNNImputer
from sklearn.metrics import roc_auc_score
from sklearn.calibration import CalibratedClassifierCV
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from lime.lime_tabular import LimeTabularExplainer

from src.dataset_configs import get_config
from src.pipeline import KerasDNNClassifier   # reuse existing Keras wrapper

FIGURES_DIR = "results/figures"
TABLES_DIR  = "results/tables"
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(TABLES_DIR,  exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Shared preprocessing  (mirrors pipeline.py exactly so results are comparable)
# ─────────────────────────────────────────────────────────────────────────────

def load_and_preprocess(dataset_name: str, k_features: int = 8):
    """Return X_train, X_test, y_train, y_test, feature_names."""
    cfg  = get_config(dataset_name)
    df   = pd.read_csv(cfg["path"], sep=cfg["sep"])

    if cfg["binarise_target"]:
        median = df[cfg["target"]].median()
        df[cfg["target"]] = (df[cfg["target"]] >= median).astype(int)

    X = df[cfg["features"]].copy()
    y = df[cfg["target"]].copy().astype(int)

    # Replace physiological zeros for Pima
    if dataset_name == "pima":
        for col in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
            X[col] = X[col].replace(0, np.nan)

    imputer = KNNImputer(n_neighbors=5)
    scaler  = MinMaxScaler()
    X = pd.DataFrame(imputer.fit_transform(X),  columns=X.columns)
    X = pd.DataFrame(scaler.fit_transform(X),   columns=X.columns)

    if dataset_name == "brfss":
        rus = RandomUnderSampler(sampling_strategy=0.5, random_state=42)
        X_arr, y_arr = rus.fit_resample(X.values, y.values)
        X = pd.DataFrame(X_arr, columns=X.columns)
        y = pd.Series(y_arr)

    smote = SMOTE(random_state=42)
    X, y  = smote.fit_resample(X, y)

    k        = min(k_features, X.shape[1])
    selector = SelectKBest(chi2, k=k)
    X_sel    = selector.fit_transform(X, y)
    feat_names = [f for f, m in zip(cfg["features"], selector.get_support()) if m]

    return train_test_split(X_sel, y, test_size=0.2,
                            random_state=42, stratify=y), feat_names


# ─────────────────────────────────────────────────────────────────────────────
# Base-learner factory  (mirrors pipeline.py)
# ─────────────────────────────────────────────────────────────────────────────

def make_base_learners(dataset_name: str, input_dim: int, skip: str = None):
    """
    Return the standard list of (name, estimator) tuples.
    skip: name of learner to omit, e.g. 'dnn'.  None = full stack.
    """
    large = dataset_name == "brfss"
    learners = {
        "rf": RandomForestClassifier(
            n_estimators=100 if large else 200,
            max_depth=10 if large else 20,
            min_samples_split=5 if large else 2,
            random_state=42, n_jobs=-1),
        "svc": SVC(
            probability=True, kernel="rbf", C=10,
            gamma="scale", random_state=42,
            max_iter=500 if large else -1),
        "xgb": XGBClassifier(
            n_estimators=100 if large else 200,
            learning_rate=0.1,
            max_depth=4 if large else 6,
            tree_method="hist",
            eval_metric="logloss",
            random_state=42, verbosity=0),
        "lgbm": LGBMClassifier(
            n_estimators=100 if large else 200,
            learning_rate=0.1,
            num_leaves=31,
            random_state=42, verbose=-1),
        "dnn": KerasDNNClassifier(
            input_dim=input_dim,
            epochs=20 if large else 50,
            batch_size=512 if large else 256),
    }
    if skip:
        learners.pop(skip, None)
    return list(learners.items())


def make_stack(dataset_name, input_dim, base_learners, meta, passthrough=False):
    large = dataset_name == "brfss"
    return StackingClassifier(
        estimators=base_learners,
        final_estimator=meta,
        cv=3 if large else 5,
        passthrough=passthrough,
        n_jobs=1)


# ─────────────────────────────────────────────────────────────────────────────
# Ablation 1 — Leave-one-learner-out
# ─────────────────────────────────────────────────────────────────────────────

def ablation_loo(dataset_name: str):
    print(f"\n{'─'*60}")
    print(f" Ablation 1 — Leave-one-learner-out  [{dataset_name.upper()}]")
    print(f"{'─'*60}")

    (X_train, X_test, y_train, y_test), feat_names = \
        load_and_preprocess(dataset_name)

    base_names = ["rf", "svc", "xgb", "lgbm", "dnn"]
    variants   = ["full_stack"] + [f"drop_{n}" for n in base_names]
    rows       = []

    for variant in variants:
        skip = variant.replace("drop_", "") if variant != "full_stack" else None
        print(f"  Training: {variant} ...", end=" ", flush=True)

        bl    = make_base_learners(dataset_name, X_train.shape[1], skip=skip)
        meta  = LogisticRegression(max_iter=1000, random_state=42)
        stack = make_stack(dataset_name, X_train.shape[1], bl, meta)
        stack.fit(X_train, y_train)

        auc = roc_auc_score(y_test, stack.predict_proba(X_test)[:, 1])
        rows.append({"dataset": dataset_name, "variant": variant, "auc": round(auc, 4)})
        print(f"AUC = {auc:.4f}")

    df = pd.DataFrame(rows)

    # Delta vs full stack
    full_auc = df.loc[df.variant == "full_stack", "auc"].values[0]
    df["delta_vs_full"] = (df["auc"] - full_auc).round(4)

    out_csv = f"{TABLES_DIR}/ablation_loo_{dataset_name}.csv"
    df.to_csv(out_csv, index=False)
    print(f"  Saved → {out_csv}")

    # Plot
    fig, ax = plt.subplots(figsize=(7, 3.5))
    colours = ["#2c7bb6" if v == "full_stack" else
               ("#d7191c" if d < 0 else "#1a9641")
               for v, d in zip(df.variant, df.delta_vs_full)]
    ax.barh(df.variant, df.auc, color=colours)
    ax.axvline(full_auc, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_xlabel("ROC-AUC")
    ax.set_title(f"Leave-one-learner-out — {dataset_name.upper()}")
    ax.set_xlim(max(0.5, df.auc.min() - 0.02), df.auc.max() + 0.02)
    for bar, auc_val in zip(ax.patches, df.auc):
        ax.text(auc_val + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{auc_val:.4f}", va="center", fontsize=8)
    plt.tight_layout()
    fig_path = f"{FIGURES_DIR}/ablation_loo_{dataset_name}.png"
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"  Saved → {fig_path}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Ablation 2 — Meta-learner comparison
# ─────────────────────────────────────────────────────────────────────────────

def ablation_meta(dataset_name: str):
    print(f"\n{'─'*60}")
    print(f" Ablation 2 — Meta-learner comparison  [{dataset_name.upper()}]")
    print(f"{'─'*60}")

    (X_train, X_test, y_train, y_test), _ = load_and_preprocess(dataset_name)

    # RidgeClassifier doesn't expose predict_proba natively — calibrate it
    ridge_cal = CalibratedClassifierCV(
        RidgeClassifier(alpha=1.0), method="isotonic", cv=3)

    meta_options = {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
        "ridge (calibrated)":  ridge_cal,
        "random_forest_meta":  RandomForestClassifier(
            n_estimators=50, max_depth=4, random_state=42, n_jobs=-1),
    }

    rows = []
    bl   = make_base_learners(dataset_name, X_train.shape[1])

    for meta_name, meta_clf in meta_options.items():
        print(f"  Meta: {meta_name} ...", end=" ", flush=True)
        stack = make_stack(dataset_name, X_train.shape[1], bl, meta_clf)
        stack.fit(X_train, y_train)
        auc = roc_auc_score(y_test, stack.predict_proba(X_test)[:, 1])
        rows.append({"dataset": dataset_name, "meta_learner": meta_name,
                     "auc": round(auc, 4)})
        print(f"AUC = {auc:.4f}")

    df = pd.DataFrame(rows)
    out_csv = f"{TABLES_DIR}/ablation_meta_{dataset_name}.csv"
    df.to_csv(out_csv, index=False)
    print(f"  Saved → {out_csv}")

    # Plot
    fig, ax = plt.subplots(figsize=(6, 3))
    best_auc = df.auc.max()
    colours  = ["#2c7bb6" if a == best_auc else "#aec7e8" for a in df.auc]
    ax.bar(df.meta_learner, df.auc, color=colours)
    ax.set_ylabel("ROC-AUC")
    ax.set_title(f"Meta-learner comparison — {dataset_name.upper()}")
    ax.set_ylim(max(0.5, df.auc.min() - 0.02), df.auc.max() + 0.03)
    for bar, auc_val in zip(ax.patches, df.auc):
        ax.text(bar.get_x() + bar.get_width() / 2, auc_val + 0.003,
                f"{auc_val:.4f}", ha="center", fontsize=8)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    fig_path = f"{FIGURES_DIR}/ablation_meta_{dataset_name}.png"
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"  Saved → {fig_path}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Ablation 3 — passthrough=True vs False
# ─────────────────────────────────────────────────────────────────────────────

def ablation_passthrough(dataset_name: str):
    print(f"\n{'─'*60}")
    print(f" Ablation 3 — passthrough True vs False  [{dataset_name.upper()}]")
    print(f"{'─'*60}")

    (X_train, X_test, y_train, y_test), _ = load_and_preprocess(dataset_name)
    bl   = make_base_learners(dataset_name, X_train.shape[1])
    meta = LogisticRegression(max_iter=1000, random_state=42)
    rows = []

    for pt in [False, True]:
        label = f"passthrough={'True' if pt else 'False'}"
        print(f"  {label} ...", end=" ", flush=True)
        stack = make_stack(dataset_name, X_train.shape[1], bl, meta,
                           passthrough=pt)
        stack.fit(X_train, y_train)
        auc = roc_auc_score(y_test, stack.predict_proba(X_test)[:, 1])
        rows.append({"dataset": dataset_name, "passthrough": str(pt),
                     "auc": round(auc, 4)})
        print(f"AUC = {auc:.4f}")

    df = pd.DataFrame(rows)
    out_csv = f"{TABLES_DIR}/ablation_passthrough_{dataset_name}.csv"
    df.to_csv(out_csv, index=False)
    print(f"  Saved → {out_csv}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Ablation 4 — LIME bootstrap stability
# ─────────────────────────────────────────────────────────────────────────────

def ablation_lime_bootstrap(dataset_name: str,
                            n_bootstrap: int = 10,
                            n_explain: int = 30):
    """
    Runs the same bootstrap stability analysis as the paper's SHAP experiment
    but for LIME.  Reports mean rank and SD per feature across n_bootstrap
    iterations, plus Kendall's τ between SHAP and LIME mean rankings.
    """
    print(f"\n{'─'*60}")
    print(f" Ablation 4 — LIME bootstrap stability  [{dataset_name.upper()}]")
    print(f"{'─'*60}")

    (X_train, X_test, y_train, y_test), feat_names = \
        load_and_preprocess(dataset_name)

    # Train the full stack once
    bl    = make_base_learners(dataset_name, X_train.shape[1])
    meta  = LogisticRegression(max_iter=1000, random_state=42)
    stack = make_stack(dataset_name, X_train.shape[1], bl, meta)
    stack.fit(X_train, y_train)

    # LIME explainer — trained on the training set
    explainer = LimeTabularExplainer(
        training_data=X_train,
        feature_names=feat_names,
        class_names=["No Diabetes", "Diabetes"],
        mode="classification",
        random_state=42,
    )

    rank_matrix = []   # shape: (n_bootstrap, n_features)

    for i in range(n_bootstrap):
        rng      = np.random.default_rng(seed=i * 7)
        idx      = rng.choice(len(X_test), size=min(n_explain, len(X_test)),
                              replace=True)
        X_sample = X_test[idx]

        importances = np.zeros(len(feat_names))
        for row in X_sample:
            exp = explainer.explain_instance(
                row, stack.predict_proba,
                num_features=len(feat_names),
                num_samples=500,
            )
            for feat_idx, weight in exp.local_exp[1]:
                importances[feat_idx] += abs(weight)

        importances /= len(X_sample)
        # Rank: 1 = most important
        ranks = len(feat_names) + 1 - importances.argsort().argsort()
        rank_matrix.append(ranks)
        print(f"  Bootstrap {i+1:2d}/{n_bootstrap} done.")

    rank_matrix = np.array(rank_matrix)   # (n_bootstrap, n_features)
    mean_ranks  = rank_matrix.mean(axis=0)
    std_ranks   = rank_matrix.std(axis=0)

    df = pd.DataFrame({
        "feature":   feat_names,
        "mean_rank": mean_ranks.round(2),
        "std_rank":  std_ranks.round(2),
    }).sort_values("mean_rank")

    out_csv = f"{TABLES_DIR}/ablation_lime_bootstrap_{dataset_name}.csv"
    df.to_csv(out_csv, index=False)
    print(f"  Saved → {out_csv}")
    print(df.to_string(index=False))

    # ── Compare mean LIME ranks to mean SHAP ranks (if available) ────────────
    shap_csv = f"results/tables/shap_lime_comparison_{dataset_name}.csv"
    if os.path.exists(shap_csv):
        shap_df  = pd.read_csv(shap_csv)
        if "shap_rank" in shap_df.columns:
            merged   = df.merge(shap_df[["feature", "shap_rank"]],
                                on="feature", how="inner")
            tau, p   = kendalltau(merged["mean_rank"], merged["shap_rank"])
            print(f"\n  LIME bootstrap vs SHAP ranking: "
                  f"Kendall τ = {tau:.3f}, p = {p:.4f}")

    # Plot
    fig, ax = plt.subplots(figsize=(7, 4))
    y_pos = np.arange(len(df))
    ax.barh(y_pos, df.mean_rank, xerr=df.std_rank,
            align="center", color="#2c7bb6", ecolor="#333", capsize=4,
            error_kw={"linewidth": 1})
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df.feature, fontsize=9)
    ax.invert_xaxis()
    ax.set_xlabel("Mean LIME rank (lower = more important)")
    ax.set_title(f"LIME bootstrap stability ({n_bootstrap} iterations)"
                 f" — {dataset_name.upper()}\nError bars = ±1 SD")
    plt.tight_layout()
    fig_path = f"{FIGURES_DIR}/ablation_lime_bootstrap_{dataset_name}.png"
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"  Saved → {fig_path}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Ablation 5 — Feature-selection k sensitivity
# ─────────────────────────────────────────────────────────────────────────────

def ablation_k_sensitivity(dataset_name: str, k_values: list = None):
    print(f"\n{'─'*60}")
    print(f" Ablation 5 — Feature-selection k sensitivity  [{dataset_name.upper()}]")
    print(f"{'─'*60}")

    cfg       = get_config(dataset_name)
    max_k     = cfg["n_features"]
    k_values  = k_values or [k for k in [5, 6, 7, 8, 10, 12]
                              if k <= max_k]

    rows = []

    for k in k_values:
        (X_train, X_test, y_train, y_test), feat_names = \
            load_and_preprocess(dataset_name, k_features=k)

        bl    = make_base_learners(dataset_name, X_train.shape[1])
        meta  = LogisticRegression(max_iter=1000, random_state=42)
        stack = make_stack(dataset_name, X_train.shape[1], bl, meta)
        print(f"  k={k}  features: {feat_names}")
        print(f"         training ...", end=" ", flush=True)
        stack.fit(X_train, y_train)
        auc = roc_auc_score(y_test, stack.predict_proba(X_test)[:, 1])
        rows.append({"dataset": dataset_name, "k": k,
                     "auc": round(auc, 4),
                     "features": "; ".join(feat_names)})
        print(f"AUC = {auc:.4f}")

    df = pd.DataFrame(rows)
    out_csv = f"{TABLES_DIR}/ablation_k_sensitivity_{dataset_name}.csv"
    df.to_csv(out_csv, index=False)
    print(f"  Saved → {out_csv}")

    # Plot
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(df.k, df.auc, marker="o", color="#2c7bb6", linewidth=1.5)
    ax.axvline(8, color="#d7191c", linestyle="--", linewidth=1,
               label="k=8 (paper default)")
    ax.set_xlabel("k (number of selected features)")
    ax.set_ylabel("ROC-AUC")
    ax.set_title(f"Feature selection sensitivity — {dataset_name.upper()}")
    ax.legend(fontsize=8)
    ax.set_xticks(df.k)
    for x, y_val in zip(df.k, df.auc):
        ax.annotate(f"{y_val:.4f}", (x, y_val),
                    textcoords="offset points", xytext=(0, 6),
                    ha="center", fontsize=7)
    plt.tight_layout()
    fig_path = f"{FIGURES_DIR}/ablation_k_sensitivity_{dataset_name}.png"
    plt.savefig(fig_path, dpi=150)
    plt.close()
    print(f"  Saved → {fig_path}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Combined summary table
# ─────────────────────────────────────────────────────────────────────────────

def build_summary(datasets: list, ablation_results: dict):
    """
    Print a single cross-dataset summary table for each ablation
    that produced AUC rows.
    """
    print(f"\n{'='*60}")
    print(" ABLATION SUMMARY")
    print(f"{'='*60}")
    for key, df_dict in ablation_results.items():
        combined = pd.concat(df_dict.values(), ignore_index=True)
        out_csv  = f"{TABLES_DIR}/ablation_summary_{key}.csv"
        combined.to_csv(out_csv, index=False)
        print(f"\n── {key.upper()} ──")
        print(combined.to_string(index=False))
        print(f"  → {out_csv}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

ABLATION_MAP = {
    "loo":         ablation_loo,
    "meta":        ablation_meta,
    "passthrough": ablation_passthrough,
    "lime":        ablation_lime_bootstrap,
    "k":           ablation_k_sensitivity,
}

def main():
    parser = argparse.ArgumentParser(
        description="Run ablation studies for the diabetes prediction paper.")
    parser.add_argument(
        "--datasets", nargs="+",
        default=["pima", "frankfurt", "brfss"],
        choices=["pima", "frankfurt", "brfss"],
        help="Datasets to run ablations on.")
    parser.add_argument(
        "--ablations", nargs="+",
        default=["all"],
        choices=list(ABLATION_MAP.keys()) + ["all"],
        help="Which ablations to run. 'all' runs every study.")
    args = parser.parse_args()

    to_run = list(ABLATION_MAP.keys()) if "all" in args.ablations \
             else args.ablations

    results = {key: {} for key in to_run}

    for ds in args.datasets:
        print(f"\n{'#'*60}")
        print(f"# Dataset: {ds.upper()}")
        print(f"{'#'*60}")
        for key in to_run:
            fn = ABLATION_MAP[key]
            try:
                results[key][ds] = fn(ds)
            except Exception as e:
                print(f"  [ERROR] {key} on {ds}: {e}")

    build_summary(args.datasets, results)


if __name__ == "__main__":
    main()
