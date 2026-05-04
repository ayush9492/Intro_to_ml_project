import numpy  as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier


def select_features(X_bin, y_bin, X_multi, n: int = 20):
    X_filtered, dropped_corr = _drop_correlated(X_bin, threshold=0.95)
    print(f"      Correlation filter: removed {len(dropped_corr)} features")

    rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
    rf.fit(X_filtered, y_bin)

    importances = pd.Series(rf.feature_importances_, index=X_filtered.columns)
    top_n = importances.nlargest(n).index.tolist()
    print(f"      Selected {n} features by RF importance")

    _plot_importances(importances.nlargest(n))

    _plot_correlation(X_filtered[top_n])

    X_bin_sel   = X_bin[top_n]
    X_multi_sel = X_multi[top_n]

    return X_bin_sel, X_multi_sel, top_n


def _drop_correlated(X: pd.DataFrame, threshold: float) -> tuple:
    corr_matrix = X.corr().abs()
    upper = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    to_drop = [col for col in upper.columns
               if any(upper[col] > threshold)]
    return X.drop(columns=to_drop), to_drop


def _plot_importances(top_importances: pd.Series):
    fig, ax = plt.subplots(figsize=(10, 6))
    top_importances.sort_values().plot(kind="barh", ax=ax, color="steelblue")
    ax.set_title("Top-N Feature Importances (Random Forest)", fontsize=14)
    ax.set_xlabel("Importance Score")
    ax.set_ylabel("Feature")
    plt.tight_layout()
    fig.savefig("results/figures/feature_importances.png", dpi=150)
    plt.close(fig)
    print("      Saved: results/figures/feature_importances.png")


def _plot_correlation(X_sel: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(X_sel.corr(), annot=False, cmap="coolwarm",
                center=0, ax=ax, linewidths=0.5)
    ax.set_title("Feature Correlation Heatmap (Selected Features)", fontsize=14)
    plt.tight_layout()
    fig.savefig("results/figures/correlation_heatmap.png", dpi=150)
    plt.close(fig)
    print("      Saved: results/figures/correlation_heatmap.png")
