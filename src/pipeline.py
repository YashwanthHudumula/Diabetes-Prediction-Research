# src/pipeline.py

import os
import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.model_selection import train_test_split
from sklearn.impute import KNNImputer
from sklearn.metrics import (accuracy_score, roc_auc_score,
                             classification_report, f1_score,
                             precision_score, recall_score,
                             matthews_corrcoef)
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.dataset_configs import get_config


# ── Keras DNN wrapped as a sklearn-compatible estimator ──────────────────────
from sklearn.base import BaseEstimator, ClassifierMixin

class KerasDNNClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, input_dim=8, epochs=50, batch_size=256, verbose=0):
        self.input_dim  = input_dim
        self.epochs     = epochs
        self.batch_size = batch_size
        self.verbose    = verbose
        self.model_     = None
        self.classes_   = None

    def _build_model(self):
        import tensorflow as tf
        from tensorflow import keras
        model = keras.Sequential([
            keras.layers.Dense(128, activation='relu',
                               input_shape=(self.input_dim,)),
            keras.layers.BatchNormalization(),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(64, activation='relu'),
            keras.layers.BatchNormalization(),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(32, activation='relu'),
            keras.layers.Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer='adam',
                      loss='binary_crossentropy',
                      metrics=['accuracy'])
        return model

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.model_   = self._build_model()
        self.model_.fit(
            X, y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            verbose=self.verbose
        )
        return self

    def predict(self, X):
        proba = self.model_.predict(X, verbose=0).flatten()
        return (proba >= 0.5).astype(int)

    def predict_proba(self, X):
        proba = self.model_.predict(X, verbose=0).flatten()
        return np.column_stack([1 - proba, proba])


# ── Main pipeline class ───────────────────────────────────────────────────────
class DiabetesPipeline:

    def __init__(self, dataset_name: str):
        self.dataset_name = dataset_name
        self.config       = get_config(dataset_name)
        self.scaler       = MinMaxScaler()
        self.imputer      = KNNImputer(n_neighbors=5)
        self.selector     = None
        self.model        = None
        self.feature_names_selected = None
        self.results      = {}

    # ── Step 1: Load ──────────────────────────────────────────────────────────
    def load_data(self):
        df = pd.read_csv(self.config['path'], sep=self.config['sep'])

        if self.config['binarise_target']:
            median = df[self.config['target']].median()
            df[self.config['target']] = (
                df[self.config['target']] >= median
            ).astype(int)

        X = df[self.config['features']].copy()
        y = df[self.config['target']].copy().astype(int)

        print(f"[{self.dataset_name}] Loaded: {X.shape} | "
              f"class balance: {y.value_counts().to_dict()}")
        return X, y

    # ── Step 2: Preprocess ────────────────────────────────────────────────────
    def preprocess(self, X, y):
        # Replace physiological zeros with NaN for PIMA
        if self.dataset_name == "pima":
            zero_cols = ["Glucose", "BloodPressure", "SkinThickness",
                         "Insulin", "BMI"]
            X[zero_cols] = X[zero_cols].replace(0, np.nan)
            print(f"[{self.dataset_name}] Zeros → NaN: "
                  f"{X.isnull().sum().sum()} missing values")

        # KNN imputation
        X_imp = pd.DataFrame(
            self.imputer.fit_transform(X),
            columns=X.columns
        )

        # MinMax scaling → [0, 1]
        X_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_imp),
            columns=X_imp.columns
        )

        # ── BRFSS: undersample majority class first to keep size manageable ──
        # Without this: 436k rows after SMOTE → stacking takes hours
        # With this:    ~70k rows after SMOTE → stacking takes ~10 minutes
        if self.dataset_name == "brfss":
            # Undersample majority to 2× minority count
            rus = RandomUnderSampler(sampling_strategy=0.5, random_state=42)
            X_scaled_arr, y_arr = rus.fit_resample(X_scaled.values, y.values)
            X_scaled = pd.DataFrame(X_scaled_arr, columns=X_scaled.columns)
            y = pd.Series(y_arr)
            print(f"[{self.dataset_name}] After undersampling: {X_scaled.shape} | "
                  f"balance: {pd.Series(y).value_counts().to_dict()}")

        # SMOTE — balance classes
        smote = SMOTE(random_state=42)
        X_bal, y_bal = smote.fit_resample(X_scaled, y)
        print(f"[{self.dataset_name}] After SMOTE: {X_bal.shape} | "
              f"balance: {pd.Series(y_bal).value_counts().to_dict()}")

        # Feature selection — keep top k features
        k = min(8, X_bal.shape[1])
        self.selector = SelectKBest(chi2, k=k)
        X_sel = self.selector.fit_transform(X_bal, y_bal)

        mask = self.selector.get_support()
        self.feature_names_selected = [
            f for f, m in zip(self.config['features'], mask) if m
        ]
        print(f"[{self.dataset_name}] Selected features: "
              f"{self.feature_names_selected}")

        return train_test_split(X_sel, y_bal,
                                test_size=0.2, random_state=42,
                                stratify=y_bal)

    # ── Step 3: Build stacking ensemble ──────────────────────────────────────
    def build_model(self, input_dim: int):
        is_large = self.dataset_name == "brfss"

        base_learners = [
            ("rf", RandomForestClassifier(
                n_estimators=100 if is_large else 200,
                max_depth=10 if is_large else 20,
                min_samples_split=5 if is_large else 2,
                random_state=42, n_jobs=-1
            )),
            ("svc", SVC(
                probability=True, kernel='rbf',
                C=10, gamma='scale', random_state=42,
                max_iter=500 if is_large else -1
            )),
            ("xgb", XGBClassifier(
                n_estimators=100 if is_large else 200,
                learning_rate=0.1,
                max_depth=4 if is_large else 6,
                tree_method='hist', device='cuda',
                eval_metric='logloss', random_state=42,
                verbosity=0
            )),
            ("lgbm", LGBMClassifier(
                n_estimators=100 if is_large else 200,
                learning_rate=0.1,
                num_leaves=31, device='cpu',
                random_state=42, verbose=-1
            )),
            ("dnn", KerasDNNClassifier(
                input_dim=input_dim,
                epochs=20 if is_large else 50,
                batch_size=512 if is_large else 256
            ))
        ]
        meta = LogisticRegression(max_iter=1000, random_state=42)
        return StackingClassifier(
            estimators=base_learners,
            final_estimator=meta,
            cv=3 if is_large else 5,
            passthrough=False,
            n_jobs=1
        )

    # ── Step 4: Train and evaluate ────────────────────────────────────────────
    def train_and_evaluate(self, X_train, X_test, y_train, y_test):
        print(f"[{self.dataset_name}] Training stacking ensemble...")
        self.model = self.build_model(X_train.shape[1])
        self.model.fit(X_train, y_train)

        y_pred = self.model.predict(X_test)
        y_prob = self.model.predict_proba(X_test)[:, 1]

        self.results = {
            "dataset":   self.dataset_name,
            "accuracy":  accuracy_score(y_test, y_pred),
            "auc":       roc_auc_score(y_test, y_prob),
            "f1":        f1_score(y_test, y_pred, average='macro'),
            "precision": precision_score(y_test, y_pred,
                                         average='macro', zero_division=0),
            "recall":    recall_score(y_test, y_pred, average='macro'),
            "mcc":       matthews_corrcoef(y_test, y_pred),
            "features":  self.feature_names_selected,
            "report":    classification_report(y_test, y_pred)
        }

        print(f"\n[{self.dataset_name}] ── Results ──────────────────")
        print(f"  Accuracy  : {self.results['accuracy']:.4f}")
        print(f"  ROC-AUC   : {self.results['auc']:.4f}")
        print(f"  F1 (macro): {self.results['f1']:.4f}")
        print(f"  MCC       : {self.results['mcc']:.4f}")
        print(f"\n{self.results['report']}")

        return X_test, y_test, y_prob

    # ── Step 5: Save pipeline ─────────────────────────────────────────────────
    def save(self):
        os.makedirs("/mnt/i/Diabetes/models", exist_ok=True)
        path = f"/mnt/i/Diabetes/models/{self.dataset_name}_pipeline.pkl"
        joblib.dump({
            "model":             self.model,
            "scaler":            self.scaler,
            "imputer":           self.imputer,
            "selector":          self.selector,
            "feature_names":     self.config['features'],
            "features_selected": self.feature_names_selected,
            "config":            self.config,
            "results":           self.results
        }, path)
        print(f"[{self.dataset_name}] Pipeline saved → {path}")

    # ── Master run method ─────────────────────────────────────────────────────
    def run(self):
        X, y                             = self.load_data()
        X_train, X_test, y_train, y_test = self.preprocess(X, y)
        X_test, y_test, y_prob           = self.train_and_evaluate(
                                               X_train, X_test, y_train, y_test)
        self.save()
        return X_test, y_test, y_prob


if __name__ == "__main__":
    all_results = {}
    for name in ["pima", "frankfurt", "brfss"]:
        print(f"\n{'='*50}")
        print(f" Training: {name.upper()}")
        print(f"{'='*50}")
        pipe = DiabetesPipeline(name)
        pipe.run()
        all_results[name] = pipe.results

    print("\n\n── SUMMARY ─────────────────────────────────────────────")
    print(f"{'Dataset':<12} {'Accuracy':>10} {'ROC-AUC':>10} {'F1':>10} {'MCC':>10}")
    print("-" * 57)
    for name, r in all_results.items():
        print(f"{name:<12} {r['accuracy']:>10.4f} {r['auc']:>10.4f} "
              f"{r['f1']:>10.4f} {r['mcc']:>10.4f}")