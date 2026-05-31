# src/robustness.py
"""
Advanced analyses for journal publication:
1. External Generalisation Experiment (cross-dataset transfer)
2. Statistical Significance Testing (Wilcoxon, McNemar)
3. Model Calibration Analysis (calibration curves, Brier score)
4. SHAP Stability Analysis (bootstrap variance)
5. Model Complexity vs Performance (AUC / training time trade-off)
"""

from src.pipeline import KerasDNNClassifier  # needed to unpickle models

import os
import time
import warnings
import itertools
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import wilcoxon, ttest_rel
from statsmodels.stats.contingency_tables import mcnemar

from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.metrics import (brier_score_loss, accuracy_score, roc_auc_score,
                             f1_score, matthews_corrcoef)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold

import shap

# ── Directories ───────────────────────────────────────────────────────────────
MODELS_DIR  = "/mnt/i/Diabetes/models"
FIGURES_DIR = "/mnt/i/Diabetes/results/figures"
TABLES_DIR  = "/mnt/i/Diabetes/results/tables"
for d in [FIGURES_DIR, TABLES_DIR]:
    os.makedirs(d, exist_ok=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
def load_bundle(dataset_name: str) -> dict:
    path = os.path.join(MODELS_DIR, f"{dataset_name}_pipeline.pkl")
    return joblib.load(path)


def get_preprocessed_data(dataset_name: str, bundle: dict):
    """Returns (X_train, X_test, y_train, y_test) in transformed space."""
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
        for col in ["Glucose", "BloodPressure", "SkinThickness",
                    "Insulin", "BMI"]:
            X[col] = X[col].replace(0, np.nan)

    X_imp    = pd.DataFrame(bundle['imputer'].transform(X), columns=X.columns)
    X_scaled = pd.DataFrame(bundle['scaler'].transform(X_imp),
                            columns=X_imp.columns)

    if dataset_name == "brfss":
        rus = RandomUnderSampler(sampling_strategy=0.5, random_state=42)
        arr, y_arr = rus.fit_resample(X_scaled.values, y.values)
        X_scaled = pd.DataFrame(arr, columns=X_scaled.columns)
        y = pd.Series(y_arr)

    smote        = SMOTE(random_state=42)
    X_bal, y_bal = smote.fit_resample(X_scaled, y)
    X_sel        = bundle['selector'].transform(X_bal)

    return train_test_split(X_sel, np.array(y_bal), test_size=0.2,
                            random_state=42, stratify=y_bal)


def get_full_preprocessed(dataset_name: str, bundle: dict):
    """Returns full balanced (X, y) after SMOTE in transformed space."""
    from src.dataset_configs import get_config
    from imblearn.over_sampling import SMOTE
    from imblearn.under_sampling import RandomUnderSampler

    cfg = get_config(dataset_name)
    df  = pd.read_csv(cfg['path'], sep=cfg['sep'])

    if cfg['binarise_target']:
        median = df[cfg['target']].median()
        df[cfg['target']] = (df[cfg['target']] >= median).astype(int)

    X = df[cfg['features']].copy()
    y = df[cfg['target']].copy().astype(int)

    if dataset_name == "pima":
        for col in ["Glucose", "BloodPressure", "SkinThickness",
                    "Insulin", "BMI"]:
            X[col] = X[col].replace(0, np.nan)

    X_imp    = pd.DataFrame(bundle['imputer'].transform(X), columns=X.columns)
    X_scaled = pd.DataFrame(bundle['scaler'].transform(X_imp),
                            columns=X_imp.columns)

    if dataset_name == "brfss":
        rus = RandomUnderSampler(sampling_strategy=0.5, random_state=42)
        arr, y_arr = rus.fit_resample(X_scaled.values, y.values)
        X_scaled = pd.DataFrame(arr, columns=X_scaled.columns)
        y = pd.Series(y_arr)

    smote        = SMOTE(random_state=42)
    X_bal, y_bal = smote.fit_resample(X_scaled, y)
    X_sel        = bundle['selector'].transform(X_bal)

    return X_sel, np.array(y_bal)


# ═════════════════════════════════════════════════════════════════════════════
# 1. EXTERNAL GENERALISATION EXPERIMENT
# ═════════════════════════════════════════════════════════════════════════════
def external_generalisation():
    """
    Train on dataset A, test on dataset B.
    Both datasets must share at least one common feature after selection.
    When feature spaces differ, we align by common features (intersection).
    """
    print("\n" + "="*60)
    print(" EXPERIMENT 1: External Generalisation")
    print("="*60)

    datasets   = ["pima", "frankfurt", "brfss"]
    bundles    = {d: load_bundle(d) for d in datasets}

    rows = []

    for train_ds, test_ds in itertools.permutations(datasets, 2):
        train_bundle = bundles[train_ds]
        test_bundle  = bundles[test_ds]

        train_feats = set(train_bundle['features_selected'])
        test_feats  = set(test_bundle['features_selected'])
        common      = sorted(train_feats & test_feats)

        if len(common) == 0:
            print(f"  [{train_ds}→{test_ds}] No common features — skipping.")
            rows.append({
                'Train': train_ds.upper(), 'Test': test_ds.upper(),
                'Common_features': 0, 'AUC': 'N/A', 'Accuracy': 'N/A',
                'F1': 'N/A', 'Note': 'No shared features'
            })
            continue

        print(f"  [{train_ds}→{test_ds}] Common features ({len(common)}): "
              f"{common}")

        # Get full preprocessed data
        X_train_full, y_train = get_full_preprocessed(train_ds, train_bundle)
        X_test_full,  y_test  = get_full_preprocessed(test_ds,  test_bundle)

        # Index of common features in each dataset
        train_idx = [train_bundle['features_selected'].index(f)
                     for f in common]
        test_idx  = [test_bundle['features_selected'].index(f)
                     for f in common]

        X_train_common = X_train_full[:, train_idx]
        X_test_common  = X_test_full[:,  test_idx]

        # Subsample for speed
        max_train = 5000
        max_test  = 2000
        if len(X_train_common) > max_train:
            idx = np.random.RandomState(42).choice(
                len(X_train_common), max_train, replace=False)
            X_train_common = X_train_common[idx]
            y_train_s      = y_train[idx]
        else:
            y_train_s = y_train

        if len(X_test_common) > max_test:
            idx = np.random.RandomState(42).choice(
                len(X_test_common), max_test, replace=False)
            X_test_common = X_test_common[idx]
            y_test_s      = y_test[idx]
        else:
            y_test_s = y_test

        # Train a fast RF on common features
        clf = RandomForestClassifier(n_estimators=100, random_state=42,
                                     n_jobs=-1)
        clf.fit(X_train_common, y_train_s)

        y_prob = clf.predict_proba(X_test_common)[:, 1]
        y_pred = clf.predict(X_test_common)

        auc  = roc_auc_score(y_test_s, y_prob)
        acc  = accuracy_score(y_test_s, y_pred)
        f1   = f1_score(y_test_s, y_pred, average='macro')

        print(f"    AUC={auc:.4f}  Acc={acc:.4f}  F1={f1:.4f}")

        rows.append({
            'Train'          : train_ds.upper(),
            'Test'           : test_ds.upper(),
            'Common_features': len(common),
            'AUC'            : round(auc, 4),
            'Accuracy'       : round(acc, 4),
            'F1'             : round(f1, 4),
            'Note'           : ', '.join(common)
        })

    df = pd.DataFrame(rows)
    path = f"{TABLES_DIR}/external_generalisation.csv"
    df.to_csv(path, index=False)
    print(f"\n  Table saved → {path}")

    # ── Heatmap of AUC ───────────────────────────────────────────────────────
    numeric_rows = [r for r in rows if r['AUC'] != 'N/A']
    if numeric_rows:
        heat_data = pd.DataFrame(numeric_rows)
        pivot     = heat_data.pivot(index='Train', columns='Test',
                                    values='AUC')
        fig, ax   = plt.subplots(figsize=(7, 5))
        sns.heatmap(pivot.astype(float), annot=True, fmt='.3f',
                    cmap='RdYlGn', vmin=0.5, vmax=1.0,
                    linewidths=0.5, ax=ax)
        ax.set_title('External Generalisation — ROC-AUC\n'
                     '(Train→Test, common features only)',
                     fontweight='bold')
        plt.tight_layout()
        img_path = f"{FIGURES_DIR}/external_generalisation_heatmap.png"
        plt.savefig(img_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Heatmap saved → {img_path}")

    return df


# ═════════════════════════════════════════════════════════════════════════════
# 2. STATISTICAL SIGNIFICANCE TESTING
# ═════════════════════════════════════════════════════════════════════════════
def statistical_significance():
    """
    Compare stacking ensemble vs each base learner using:
    - Wilcoxon signed-rank test on 10-fold CV AUC scores
    - McNemar test on test set predictions
    """
    print("\n" + "="*60)
    print(" EXPERIMENT 2: Statistical Significance Testing")
    print("="*60)

    datasets = ["pima", "frankfurt", "brfss"]
    all_rows = []

    for dataset_name in datasets:
        print(f"\n  [{dataset_name.upper()}]")
        bundle = load_bundle(dataset_name)

        X_train, X_test, y_train, y_test = get_preprocessed_data(
            dataset_name, bundle)

        # Subsample large datasets
        max_n = 3000
        if len(X_train) > max_n:
            idx     = np.random.RandomState(42).choice(
                len(X_train), max_n, replace=False)
            X_cv    = X_train[idx]
            y_cv    = np.array(y_train)[idx]
        else:
            X_cv, y_cv = X_train, np.array(y_train)

        n_feats = X_train.shape[1]
        cv      = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

        models = {
            'RF'      : RandomForestClassifier(n_estimators=100,
                                               random_state=42, n_jobs=-1),
            'XGBoost' : XGBClassifier(n_estimators=100, tree_method='hist',
                                      device='cuda', eval_metric='logloss',
                                      random_state=42, verbosity=0),
            'LightGBM': LGBMClassifier(n_estimators=100, device='cpu',
                                       random_state=42, verbose=-1),
            'LR'      : LogisticRegression(max_iter=1000, random_state=42),
            'Stacking': bundle['model']
        }

        # 10-fold AUC for each model
        auc_scores = {}
        for name, clf in models.items():
            fold_aucs = []
            for train_idx, val_idx in cv.split(X_cv, y_cv):
                Xtr, Xval = X_cv[train_idx], X_cv[val_idx]
                ytr, yval = y_cv[train_idx], y_cv[val_idx]
                try:
                    clf.fit(Xtr, ytr)
                    prob = clf.predict_proba(Xval)[:, 1]
                    fold_aucs.append(roc_auc_score(yval, prob))
                except Exception:
                    fold_aucs.append(np.nan)
            auc_scores[name] = fold_aucs
            print(f"    {name:12s}: mean AUC = "
                  f"{np.nanmean(fold_aucs):.4f} ± "
                  f"{np.nanstd(fold_aucs):.4f}")

        # Wilcoxon: Stacking vs each base learner
        stack_aucs = np.array(auc_scores['Stacking'])
        for name in ['RF', 'XGBoost', 'LightGBM', 'LR']:
            base_aucs = np.array(auc_scores[name])
            try:
                stat, p = wilcoxon(stack_aucs, base_aucs)
            except ValueError:
                stat, p = np.nan, np.nan
            sig = "✓ sig." if (not np.isnan(p) and p < 0.05) else "n.s."
            print(f"    Wilcoxon Stacking vs {name:12s}: "
                  f"p={p:.4f}  {sig}")
            all_rows.append({
                'Dataset'   : dataset_name.upper(),
                'Comparison': f"Stacking vs {name}",
                'Stack_AUC' : round(np.nanmean(stack_aucs), 4),
                'Base_AUC'  : round(np.nanmean(base_aucs), 4),
                'Wilcoxon_p': round(p, 4) if not np.isnan(p) else 'N/A',
                'Significant': sig
            })

        # McNemar: on test set
        stack_preds = bundle['model'].predict(X_test)
        for name, clf in models.items():
            if name == 'Stacking':
                continue
            try:
                clf.fit(X_train, y_train)
                base_preds = clf.predict(X_test)
                # Contingency table for McNemar
                b = np.sum((stack_preds == y_test) &
                           (base_preds  != y_test))
                c = np.sum((stack_preds != y_test) &
                           (base_preds  == y_test))
                table = [[0, b], [c, 0]]
                result = mcnemar(table, exact=True)
                print(f"    McNemar  Stacking vs {name:12s}: "
                      f"p={result.pvalue:.4f}")
            except Exception as e:
                print(f"    McNemar  Stacking vs {name:12s}: error ({e})")

    df = pd.DataFrame(all_rows)
    path = f"{TABLES_DIR}/statistical_significance.csv"
    df.to_csv(path, index=False)
    print(f"\n  Table saved → {path}")

    # ── Plot: mean AUC bar chart with significance markers ───────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=False)
    model_names = ['RF', 'XGBoost', 'LightGBM', 'LR', 'Stacking']
    colors      = ['#5B9BD5', '#ED7D31', '#A9D18E', '#FFC000', '#FF4444']

    for ax, dataset_name in zip(axes, datasets):
        bundle     = load_bundle(dataset_name)
        X_tr, X_te, y_tr, y_te = get_preprocessed_data(dataset_name, bundle)
        max_n = 2000
        if len(X_tr) > max_n:
            idx  = np.random.RandomState(42).choice(len(X_tr), max_n,
                                                     replace=False)
            X_tr = X_tr[idx]; y_tr = y_tr[idx]

        aucs = []
        for mname, clf in zip(model_names, [
            RandomForestClassifier(n_estimators=100, random_state=42,
                                   n_jobs=-1),
            XGBClassifier(n_estimators=100, tree_method='hist',
                          device='cuda', eval_metric='logloss',
                          random_state=42, verbosity=0),
            LGBMClassifier(n_estimators=100, device='cpu',
                           random_state=42, verbose=-1),
            LogisticRegression(max_iter=1000, random_state=42),
            bundle['model']
        ]):
            try:
                clf.fit(X_tr, y_tr)
                prob = clf.predict_proba(X_te)[:, 1]
                aucs.append(roc_auc_score(y_te, prob))
            except Exception:
                aucs.append(0)

        bars = ax.bar(model_names, aucs, color=colors, edgecolor='white',
                      linewidth=0.5)
        ax.set_ylim(0.5, 1.0)
        ax.set_title(dataset_name.upper(), fontweight='bold')
        ax.set_ylabel('ROC-AUC')
        ax.set_xticklabels(model_names, rotation=30, ha='right', fontsize=8)
        for bar, auc in zip(bars, aucs):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{auc:.3f}', ha='center', va='bottom', fontsize=7)

    fig.suptitle('Model Comparison — ROC-AUC per Dataset',
                 fontweight='bold', fontsize=13)
    plt.tight_layout()
    img_path = f"{FIGURES_DIR}/model_comparison_auc.png"
    plt.savefig(img_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Plot saved → {img_path}")

    return df


# ═════════════════════════════════════════════════════════════════════════════
# 3. MODEL CALIBRATION ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════
def calibration_analysis():
    """
    Calibration curves + Brier scores for stacking vs base learners.
    A well-calibrated model: predicted probability ≈ actual frequency.
    """
    print("\n" + "="*60)
    print(" EXPERIMENT 3: Model Calibration Analysis")
    print("="*60)

    datasets = ["pima", "frankfurt", "brfss"]
    all_rows = []

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ax, dataset_name in zip(axes, datasets):
        bundle = load_bundle(dataset_name)
        X_train, X_test, y_train, y_test = get_preprocessed_data(
            dataset_name, bundle)

        models = {
            'RF'      : RandomForestClassifier(n_estimators=100,
                                               random_state=42, n_jobs=-1),
            'XGBoost' : XGBClassifier(n_estimators=100, tree_method='hist',
                                      device='cuda', eval_metric='logloss',
                                      random_state=42, verbosity=0),
            'Stacking': bundle['model']
        }

        ax.plot([0, 1], [0, 1], 'k--', label='Perfect calibration', lw=1)
        colors_cal = ['#5B9BD5', '#ED7D31', '#FF4444']

        for (name, clf), color in zip(models.items(), colors_cal):
            try:
                if name != 'Stacking':
                    clf.fit(X_train, y_train)
                prob = clf.predict_proba(X_test)[:, 1]
                frac_pos, mean_pred = calibration_curve(y_test, prob,
                                                        n_bins=10)
                brier = brier_score_loss(y_test, prob)
                ax.plot(mean_pred, frac_pos, marker='o', color=color,
                        label=f'{name} (Brier={brier:.3f})', lw=1.5, ms=4)
                all_rows.append({
                    'Dataset'    : dataset_name.upper(),
                    'Model'      : name,
                    'Brier_score': round(brier, 4),
                    'AUC'        : round(roc_auc_score(y_test, prob), 4)
                })
                print(f"  [{dataset_name.upper()}] {name:12s}: "
                      f"Brier={brier:.4f}")
            except Exception as e:
                print(f"  [{dataset_name.upper()}] {name}: error ({e})")

        ax.set_xlabel('Mean Predicted Probability')
        ax.set_ylabel('Fraction of Positives')
        ax.set_title(f'Calibration — {dataset_name.upper()}',
                     fontweight='bold')
        ax.legend(fontsize=7)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)

    fig.suptitle('Model Calibration Curves', fontweight='bold', fontsize=13)
    plt.tight_layout()
    img_path = f"{FIGURES_DIR}/calibration_curves.png"
    plt.savefig(img_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Calibration plot saved → {img_path}")

    df = pd.DataFrame(all_rows)
    path = f"{TABLES_DIR}/calibration_brier_scores.csv"
    df.to_csv(path, index=False)
    print(f"  Brier score table saved → {path}")

    return df


# ═════════════════════════════════════════════════════════════════════════════
# 4. SHAP STABILITY ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════
def shap_stability_analysis(n_bootstrap: int = 10):
    """
    Bootstrap SHAP: repeat SHAP computation n times with different random
    subsets of test data. Report mean and std of feature rankings.
    Low std = stable / reliable explanation.
    """
    print("\n" + "="*60)
    print(" EXPERIMENT 4: SHAP Stability Analysis")
    print("="*60)

    datasets = ["pima", "frankfurt", "brfss"]
    all_rows = []

    for dataset_name in datasets:
        print(f"\n  [{dataset_name.upper()}]")
        bundle = load_bundle(dataset_name)
        model  = bundle['model']
        feats  = bundle['features_selected']

        X_train, X_test, y_train, y_test = get_preprocessed_data(
            dataset_name, bundle)

        background  = X_train[np.random.RandomState(0).choice(
            len(X_train), size=min(50, len(X_train)), replace=False)]
        predict_fn  = lambda x: model.predict_proba(x)[:, 1]
        explainer   = shap.KernelExplainer(predict_fn, background)

        n_explain   = min(30, len(X_test))
        boot_ranks  = []

        for b in range(n_bootstrap):
            rng = np.random.RandomState(b)
            idx = rng.choice(len(X_test), size=n_explain, replace=False)
            sv  = explainer.shap_values(X_test[idx], nsamples=50,
                                        l1_reg='aic')
            mean_abs = np.abs(sv).mean(axis=0)
            ranks    = pd.Series(mean_abs).rank(ascending=False).values
            boot_ranks.append(ranks)
            print(f"    Bootstrap {b+1}/{n_bootstrap} done")

        boot_ranks = np.array(boot_ranks)   # shape (n_bootstrap, n_features)
        mean_rank  = boot_ranks.mean(axis=0)
        std_rank   = boot_ranks.std(axis=0)

        print(f"\n  Feature stability (lower std = more stable):")
        for f, mr, sr in sorted(zip(feats, mean_rank, std_rank),
                                 key=lambda x: x[1]):
            stability = "✓ Stable" if sr < 1.5 else "~ Moderate" if sr < 2.5 \
                        else "✗ Unstable"
            print(f"    {f:35s}: rank={mr:.2f} ± {sr:.2f}  {stability}")
            all_rows.append({
                'Dataset'   : dataset_name.upper(),
                'Feature'   : f,
                'Mean_rank' : round(mr, 3),
                'Std_rank'  : round(sr, 3),
                'Stability' : stability
            })

        # ── Plot ─────────────────────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(8, max(4, len(feats) * 0.5)))
        sorted_order = np.argsort(mean_rank)
        y_pos   = np.arange(len(feats))
        ax.barh(y_pos, mean_rank[sorted_order], xerr=std_rank[sorted_order],
                align='center', color='steelblue', ecolor='gray',
                capsize=4, alpha=0.8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([feats[i] for i in sorted_order])
        ax.invert_xaxis()
        ax.set_xlabel('Mean SHAP Rank (lower = more important)')
        ax.set_title(f'SHAP Stability — {dataset_name.upper()}\n'
                     f'Error bars = ±1 std over {n_bootstrap} bootstraps',
                     fontweight='bold')
        plt.tight_layout()
        img_path = f"{FIGURES_DIR}/shap_stability_{dataset_name}.png"
        plt.savefig(img_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Stability plot saved → {img_path}")

    df = pd.DataFrame(all_rows)
    path = f"{TABLES_DIR}/shap_stability.csv"
    df.to_csv(path, index=False)
    print(f"\n  Stability table saved → {path}")

    return df


# ═════════════════════════════════════════════════════════════════════════════
# 5. MODEL COMPLEXITY vs PERFORMANCE
# ═════════════════════════════════════════════════════════════════════════════
def complexity_vs_performance():
    """
    Train each model, record wall-clock training time and test AUC.
    Produces the efficiency trade-off table and scatter plot.
    """
    print("\n" + "="*60)
    print(" EXPERIMENT 5: Model Complexity vs Performance")
    print("="*60)

    datasets = ["pima", "frankfurt", "brfss"]
    all_rows = []

    model_configs = {
        'Logistic Regression': lambda: LogisticRegression(
            max_iter=1000, random_state=42),
        'Random Forest'      : lambda: RandomForestClassifier(
            n_estimators=100, random_state=42, n_jobs=-1),
        'XGBoost'            : lambda: XGBClassifier(
            n_estimators=100, tree_method='hist', device='cuda',
            eval_metric='logloss', random_state=42, verbosity=0),
        'LightGBM'           : lambda: LGBMClassifier(
            n_estimators=100, device='cpu', random_state=42, verbose=-1),
        'SVC'                : lambda: SVC(
            probability=True, kernel='rbf', C=10,
            gamma='scale', random_state=42),
        'Stacking Ensemble'  : None   # use saved model
    }

    for dataset_name in datasets:
        print(f"\n  [{dataset_name.upper()}]")
        bundle = load_bundle(dataset_name)
        X_train, X_test, y_train, y_test = get_preprocessed_data(
            dataset_name, bundle)

        # Subsample for consistent timing
        max_n = 2000
        if len(X_train) > max_n:
            idx     = np.random.RandomState(42).choice(
                len(X_train), max_n, replace=False)
            X_tr    = X_train[idx]; y_tr = y_train[idx]
        else:
            X_tr, y_tr = X_train, y_train

        for mname, clf_fn in model_configs.items():
            try:
                if mname == 'Stacking Ensemble':
                    clf = bundle['model']
                    t0  = time.time()
                    # Stacking already trained — just record predict time
                    prob = clf.predict_proba(X_test)[:, 1]
                    train_time = bundle['results'].get('train_time', 'N/A')
                    inf_time   = time.time() - t0
                else:
                    clf  = clf_fn()
                    t0   = time.time()
                    clf.fit(X_tr, y_tr)
                    train_time = round(time.time() - t0, 2)
                    t1   = time.time()
                    prob = clf.predict_proba(X_test)[:, 1]
                    inf_time = round(time.time() - t1, 4)

                auc = roc_auc_score(y_test, prob)
                f1  = f1_score(y_test, clf.predict(X_test)
                               if mname != 'Stacking Ensemble'
                               else bundle['model'].predict(X_test),
                               average='macro')

                print(f"    {mname:22s}: AUC={auc:.4f}  "
                      f"train={train_time}s  infer={inf_time:.4f}s")

                all_rows.append({
                    'Dataset'       : dataset_name.upper(),
                    'Model'         : mname,
                    'AUC'           : round(auc, 4),
                    'F1'            : round(f1, 4),
                    'Train_time_s'  : train_time,
                    'Infer_time_s'  : round(inf_time, 4)
                })
            except Exception as e:
                print(f"    {mname}: error ({e})")

    df = pd.DataFrame(all_rows)
    path = f"{TABLES_DIR}/complexity_vs_performance.csv"
    df.to_csv(path, index=False)
    print(f"\n  Table saved → {path}")

    # ── Scatter plot: training time vs AUC ───────────────────────────────────
    numeric_df = df[df['Train_time_s'] != 'N/A'].copy()
    numeric_df['Train_time_s'] = numeric_df['Train_time_s'].astype(float)

    if not numeric_df.empty:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=False)
        colors_map = {
            'Logistic Regression': '#A9D18E',
            'Random Forest'      : '#5B9BD5',
            'XGBoost'            : '#ED7D31',
            'LightGBM'           : '#FFC000',
            'SVC'                : '#9B59B6',
            'Stacking Ensemble'  : '#FF4444'
        }

        for ax, dataset_name in zip(axes, datasets):
            sub = numeric_df[numeric_df['Dataset'] == dataset_name.upper()]
            for _, row in sub.iterrows():
                color = colors_map.get(row['Model'], 'gray')
                ax.scatter(row['Train_time_s'], row['AUC'],
                           color=color, s=120, zorder=5,
                           label=row['Model'])
                ax.annotate(row['Model'].split()[0],
                            (row['Train_time_s'], row['AUC']),
                            textcoords='offset points',
                            xytext=(5, 3), fontsize=7)

            ax.set_xlabel('Training Time (s)')
            ax.set_ylabel('ROC-AUC')
            ax.set_title(f'{dataset_name.upper()}', fontweight='bold')
            ax.set_ylim(0.5, 1.0)

        # Single legend
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=6,
                   fontsize=8, bbox_to_anchor=(0.5, -0.08))
        fig.suptitle('Model Complexity vs Performance\n'
                     '(Training Time vs ROC-AUC)',
                     fontweight='bold', fontsize=13)
        plt.tight_layout()
        img_path = f"{FIGURES_DIR}/complexity_vs_performance.png"
        plt.savefig(img_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Scatter plot saved → {img_path}")

    return df


# ═════════════════════════════════════════════════════════════════════════════
# MASTER RUNNER
# ═════════════════════════════════════════════════════════════════════════════
def run_all(skip_shap_stability: bool = False):
    """
    Run all 5 experiments in sequence.
    Set skip_shap_stability=True to skip the slow bootstrap SHAP (exp 4).
    """
    np.random.seed(42)

    print("\n" + "█"*60)
    print("  ROBUSTNESS & ADVANCED ANALYSES")
    print("█"*60)

    ext_df   = external_generalisation()
    stat_df  = statistical_significance()
    cal_df   = calibration_analysis()

    if not skip_shap_stability:
        stab_df  = shap_stability_analysis(n_bootstrap=10)
    else:
        print("\n  [Skipping SHAP stability — set skip_shap_stability=False "
              "to run]")

    comp_df  = complexity_vs_performance()

    print("\n\n" + "█"*60)
    print("  ALL EXPERIMENTS COMPLETE")
    print("█"*60)
    print(f"  Figures → {FIGURES_DIR}")
    print(f"  Tables  → {TABLES_DIR}")
    print("\n  Files generated:")
    for f in sorted(os.listdir(TABLES_DIR)):
        print(f"    {TABLES_DIR}/{f}")


if __name__ == "__main__":
    # Set skip_shap_stability=True for a fast run (~15 min)
    # Set skip_shap_stability=False for full run (~45 min)
    run_all(skip_shap_stability=False)