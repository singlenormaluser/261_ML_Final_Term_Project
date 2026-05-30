"""
Preprocessing + Modeling + Evaluation
Online Shoppers Purchasing Intention Dataset

Pipeline: Preprocessing -> Logistic Regression -> Decision Tree -> Random Forest -> SVM -> Comparison

Usage:
    python modeling.py
"""
import time
import urllib.request
from itertools import product
from pathlib import Path

import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    roc_auc_score, f1_score, classification_report,
    RocCurveDisplay, ConfusionMatrixDisplay,
)

# ─── Paths ────────────────────────────────────────────────────────────────────
DATA_PATH   = Path("data/raw/online_shoppers_intention.csv")
FIGURES_DIR = Path("results/figures")
MODELS_DIR  = Path("models")
DATA_URL    = "https://archive.ics.uci.edu/ml/machine-learning-databases/00468/online_shoppers_intention.csv"

DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["figure.dpi"] = 110


# ─── 0. Download data ─────────────────────────────────────────────────────────
def download_data():
    if not DATA_PATH.exists():
        print("Downloading dataset...")
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
        print("Download complete.")
    else:
        print("Dataset already exists, skipping download.")


# ─── 1. Preprocessing ─────────────────────────────────────────────────────────
def load_and_preprocess():
    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=["Revenue"])
    y = df["Revenue"].astype(int)

    # Month, VisitorType: nominal -> One-Hot Encoding
    X = pd.get_dummies(X, columns=["Month", "VisitorType"], drop_first=False)
    # Weekend: bool -> int
    X["Weekend"] = X["Weekend"].astype(int)

    print(f"Features after encoding: {X.shape[1]}")
    print(f"Samples: {len(y):,}  |  Purchase (1): {y.sum():,} ({y.mean()*100:.1f}%)")
    return X, y


def split_data(X, y):
    # Train 70% / Val 15% / Test 15% — Stratified
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.15 / 0.85, random_state=42, stratify=y_temp
    )
    print(f"Train: {len(y_train):,}  Val: {len(y_val):,}  Test: {len(y_test):,}")
    print(
        f"Purchase rate — Train: {y_train.mean()*100:.1f}%  "
        f"Val: {y_val.mean()*100:.1f}%  "
        f"Test: {y_test.mean()*100:.1f}%"
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


# ─── 2. Utilities ─────────────────────────────────────────────────────────────
def evaluate(model, X, y, label=""):
    """Return AUC-ROC and F1 (macro)."""
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]
    auc    = roc_auc_score(y, y_prob)
    f1     = f1_score(y, y_pred, average="macro", zero_division=0)
    if label:
        print(f"[{label}]  AUC-ROC: {auc:.4f}  |  F1 (macro): {f1:.4f}")
    return {"auc": auc, "f1": f1}


def tune_and_fit(name, pipeline, param_grid, X_train, y_train, X_val, y_val):
    """
    Grid search on val set (AUC criterion).
    Re-trains the winner on Train+Val combined.
    """
    keys   = list(param_grid.keys())
    combos = list(product(*param_grid.values()))
    best_auc, best_params = -1, None

    for vals in combos:
        params = dict(zip(keys, vals))
        pipeline.set_params(**params)
        pipeline.fit(X_train, y_train)
        auc = roc_auc_score(y_val, pipeline.predict_proba(X_val)[:, 1])
        if auc > best_auc:
            best_auc, best_params = auc, params

    print(f"[{name}] Best params: {best_params}  |  Val AUC: {best_auc:.4f}")

    # Refit on Train+Val
    X_full = pd.concat([X_train, X_val])
    y_full = pd.concat([y_train, y_val])
    pipeline.set_params(**best_params)
    t0 = time.perf_counter()
    pipeline.fit(X_full, y_full)
    print(f"[{name}] Refitted on Train+Val ({time.perf_counter()-t0:.1f}s)")

    return pipeline, best_params


# ─── 3. Logistic Regression (baseline) ───────────────────────────────────────
def train_logistic_regression(X_train, y_train, X_val, y_val):
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
        )),
    ])
    param_grid = {"clf__C": [0.01, 0.1, 1.0, 10.0]}
    model, best = tune_and_fit(
        "Logistic Regression", pipeline, param_grid,
        X_train, y_train, X_val, y_val,
    )
    joblib.dump(model, MODELS_DIR / "logistic_regression.joblib")
    return model


# ─── 4. Decision Tree ─────────────────────────────────────────────────────────
def train_decision_tree(X_train, y_train, X_val, y_val):
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", DecisionTreeClassifier(
            class_weight="balanced",
            random_state=42,
        )),
    ])
    param_grid = {
        "clf__max_depth":         [3, 5, 7, 10, None],
        "clf__min_samples_split": [2, 10, 20],
    }
    model, best = tune_and_fit(
        "Decision Tree", pipeline, param_grid,
        X_train, y_train, X_val, y_val,
    )
    joblib.dump(model, MODELS_DIR / "decision_tree.joblib")
    return model


# ─── 5. Random Forest ─────────────────────────────────────────────────────────
def train_random_forest(X_train, y_train, X_val, y_val):
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )),
    ])
    param_grid = {
        "clf__n_estimators": [100, 300],
        "clf__max_depth":    [None, 10, 20],
        "clf__max_features": ["sqrt", 0.3],
    }
    model, best = tune_and_fit(
        "Random Forest", pipeline, param_grid,
        X_train, y_train, X_val, y_val,
    )
    joblib.dump(model, MODELS_DIR / "random_forest.joblib")
    return model


# ─── 6. SVM (RBF kernel) ──────────────────────────────────────────────────────
def train_svm(X_train, y_train, X_val, y_val):
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(
            kernel="rbf",
            class_weight="balanced",
            probability=True,
            cache_size=500,
            random_state=42,
        )),
    ])
    param_grid = {
        "clf__C":     [0.1, 1.0, 10.0],
        "clf__gamma": ["scale", 0.01, 0.1],
    }
    model, best = tune_and_fit(
        "SVM", pipeline, param_grid,
        X_train, y_train, X_val, y_val,
    )
    joblib.dump(model, MODELS_DIR / "svm.joblib")
    return model


# ─── 6. Final evaluation on test set ──────────────────────────────────────────
def final_evaluation(models, X_test, y_test):
    print("\n=== Final Test Results ===")
    results = {}
    for name, model in models.items():
        results[name] = evaluate(model, X_test, y_test, label=name)

    results_df = pd.DataFrame(results).T
    results_df.columns = ["AUC-ROC", "F1 (macro)"]
    print(results_df.sort_values("AUC-ROC", ascending=False))
    return results


# ─── 7. ROC curves ────────────────────────────────────────────────────────────
def plot_roc_curves(models, X_test, y_test):
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, model in models.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", label="Random (AUC=0.5)")
    ax.set_title("ROC Curve Comparison")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "roc_curves.png")
    plt.show()


# ─── 8. Confusion matrix (best model) ─────────────────────────────────────────
def plot_confusion_matrix(models, results, X_test, y_test):
    best_name  = max(results, key=lambda k: results[k]["auc"])
    best_model = models[best_name]
    print(f"Best model: {best_name}")

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_estimator(
        best_model, X_test, y_test,
        display_labels=["No Purchase", "Purchase"],
        cmap="Blues", ax=ax,
    )
    ax.set_title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "confusion_matrix_best.png")
    plt.show()
    return best_name, best_model


# ─── 9. Feature importance (Decision Tree & Random Forest) ───────────────────
def plot_feature_importance(dt_model, rf_model, X_train):
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    for ax, (model, label, fname) in zip(axes, [
        (dt_model, "Decision Tree",  "feature_importance_dt.png"),
        (rf_model, "Random Forest",  "feature_importance_rf.png"),
    ]):
        importances = model.named_steps["clf"].feature_importances_
        feat_df = (
            pd.DataFrame({"feature": X_train.columns, "importance": importances})
            .sort_values("importance", ascending=False)
            .head(15)
        )
        ax.barh(feat_df["feature"][::-1], feat_df["importance"][::-1], color="steelblue")
        ax.set_title(f"Top 15 Feature Importances ({label})")
        ax.set_xlabel("Importance")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_importance_comparison.png")
    plt.show()


# ─── 10. Failure case analysis ────────────────────────────────────────────────
def plot_failure_analysis(best_model, X_test, y_test):
    y_pred = best_model.predict(X_test)

    fn_mask = (y_test == 1) & (y_pred == 0)
    fp_mask = (y_test == 0) & (y_pred == 1)

    print(f"False Negatives (missed purchases): {fn_mask.sum()}")
    print(f"False Positives (wrong purchase predictions): {fp_mask.sum()}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, (mask, label, color) in zip(axes, [
        (fn_mask, "False Negative (missed purchase)", "coral"),
        (fp_mask, "False Positive (wrong prediction)", "steelblue"),
    ]):
        X_test.loc[mask, "PageValues"].hist(bins=30, ax=ax, color=color, edgecolor="white")
        ax.set_title(f"{label}\nPageValues distribution (n={mask.sum()})")
        ax.set_xlabel("PageValues")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "failure_analysis.png")
    plt.show()


# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    download_data()

    X, y = load_and_preprocess()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    print("\n--- Training Logistic Regression ---")
    lr_model = train_logistic_regression(X_train, y_train, X_val, y_val)

    print("\n--- Training Decision Tree ---")
    dt_model = train_decision_tree(X_train, y_train, X_val, y_val)

    print("\n--- Training Random Forest ---")
    rf_model = train_random_forest(X_train, y_train, X_val, y_val)

    print("\n--- Training SVM ---")
    svm_model = train_svm(X_train, y_train, X_val, y_val)

    models = {
        "Logistic Regression": lr_model,
        "Decision Tree":       dt_model,
        "Random Forest":       rf_model,
        "SVM":                 svm_model,
    }

    results = final_evaluation(models, X_test, y_test)

    plot_roc_curves(models, X_test, y_test)
    best_name, best_model = plot_confusion_matrix(models, results, X_test, y_test)
    plot_feature_importance(dt_model, rf_model, X_train)
    plot_failure_analysis(best_model, X_test, y_test)

    print("\nAll done. Models saved to:", MODELS_DIR)
    print("Figures saved to:", FIGURES_DIR)
