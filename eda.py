"""
Exploratory Data Analysis
Online Shoppers Purchasing Intention Dataset

Usage:
    python eda.py
"""
import urllib.request
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ─── Paths ────────────────────────────────────────────────────────────────────
DATA_PATH    = Path("data/raw/online_shoppers_intention.csv")
FIGURES_DIR  = Path("results/figures")
DATA_URL     = "https://archive.ics.uci.edu/ml/machine-learning-databases/00468/online_shoppers_intention.csv"

DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["figure.dpi"] = 110
sns.set_style("whitegrid")


# ─── 0. Download data ─────────────────────────────────────────────────────────
def download_data():
    if not DATA_PATH.exists():
        print("Downloading dataset...")
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
        print("Download complete.")
    else:
        print("Dataset already exists, skipping download.")


# ─── 1. Basic info ────────────────────────────────────────────────────────────
def basic_info(df):
    print("=" * 50)
    print(f"Shape: {df.shape}")
    print("=" * 50)
    print(df.info())
    print("\nMissing values:")
    print(df.isnull().sum())
    print("\nDescriptive statistics:")
    print(df.describe())


# ─── 2. Class distribution ────────────────────────────────────────────────────
def plot_class_distribution(df):
    counts = df["Revenue"].value_counts()
    pct    = df["Revenue"].value_counts(normalize=True) * 100

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(
        ["No Purchase (False)", "Purchase (True)"],
        counts.values,
        color=["steelblue", "coral"],
        width=0.5,
    )
    ax.set_ylim(0, max(counts.values) * 1.2)
    for bar, (c, p) in zip(bars, zip(counts.values, pct.values)):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts.values) * 0.02,
            f"{c:,}\n({p:.1f}%)",
            ha="center", va="bottom", fontsize=11,
        )
    ax.set_title("Target Class Distribution (Revenue)")
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "class_distribution.png")
    plt.show()
    print(f"Class ratio: {counts[False]:,} : {counts[True]:,} = {counts[False]/counts[True]:.1f} : 1")


# ─── 3. Numerical feature distributions ───────────────────────────────────────
def plot_num_distributions(df):
    num_cols = [c for c in df.select_dtypes(include=np.number).columns if c != "Revenue"]

    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    for ax, col in zip(axes.flatten(), num_cols):
        df[col].hist(bins=40, ax=ax, color="steelblue", edgecolor="white")
        ax.set_title(col, fontsize=9)
        ax.set_xlabel("")
    for ax in axes.flatten()[len(num_cols):]:
        ax.set_visible(False)
    plt.suptitle("Numerical Feature Distributions", y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "num_distributions.png")
    plt.show()


# ─── 4. Key features by Revenue ───────────────────────────────────────────────
def plot_key_features(df):
    key_cols = ["PageValues", "BounceRates", "ExitRates", "ProductRelated_Duration"]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, col in zip(axes, key_cols):
        df.boxplot(column=col, by="Revenue", ax=ax)
        ax.set_title(col, fontsize=9)
        ax.set_xlabel("Revenue")
    plt.suptitle("Key Features by Purchase (Revenue)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "key_features_by_revenue.png")
    plt.show()


# ─── 5. Categorical purchase rates ────────────────────────────────────────────
def plot_cat_purchase_rates(df):
    cat_cols = ["Month", "VisitorType", "Weekend"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col in zip(axes, cat_cols):
        vc = df.groupby(col)["Revenue"].mean().sort_values(ascending=False)
        vc.plot(kind="bar", ax=ax, color="coral", edgecolor="white")
        ax.set_title(f"Purchase Rate by {col}")
        ax.set_ylabel("Purchase Rate")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "cat_purchase_rates.png")
    plt.show()


# ─── 6. Correlation heatmap ───────────────────────────────────────────────────
def plot_correlation(df):
    num_cols = [c for c in df.select_dtypes(include=np.number).columns if c != "Revenue"]
    corr = df[num_cols + ["Revenue"]].corr()

    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="coolwarm",
        center=0, linewidths=0.5, ax=ax,
    )
    ax.set_title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "correlation_heatmap.png")
    plt.show()


# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    download_data()
    df = pd.read_csv(DATA_PATH)

    basic_info(df)
    plot_class_distribution(df)
    plot_num_distributions(df)
    plot_key_features(df)
    plot_cat_purchase_rates(df)
    plot_correlation(df)

    print("\nEDA complete. Figures saved to:", FIGURES_DIR)
