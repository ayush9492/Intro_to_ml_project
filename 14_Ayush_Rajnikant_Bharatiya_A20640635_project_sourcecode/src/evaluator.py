import json
import numpy  as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    roc_curve, classification_report,
)


def evaluate_all(all_results: dict, le) -> dict:
    """Print and return metrics for every model × task combination."""
    summary = {}

    for model_name, tasks in all_results.items():
        summary[model_name] = {}

        b = tasks["binary"]
        yt, yp = b["y_true"], b["y_pred"]
        metrics_b = {
            "accuracy":  accuracy_score(yt, yp),
            "precision": precision_score(yt, yp, zero_division=0),
            "recall":    recall_score(yt, yp, zero_division=0),
            "f1":        f1_score(yt, yp, zero_division=0),
            "train_time": b["train_time"],
        }
        if b.get("y_prob") is not None:
            metrics_b["roc_auc"] = roc_auc_score(yt, b["y_prob"])
        summary[model_name]["binary"] = metrics_b

        m = tasks["multi"]
        yt_m, yp_m = m["y_true"], m["y_pred"]
        metrics_m = {
            "accuracy":  accuracy_score(yt_m, yp_m),
            "f1_macro":  f1_score(yt_m, yp_m, average="macro",  zero_division=0),
            "f1_weighted": f1_score(yt_m, yp_m, average="weighted", zero_division=0),
            "train_time": m["train_time"],
        }
        summary[model_name]["multi"] = metrics_m

        print(f"\n  {'─'*50}")
        print(f"  {model_name}")
        print(f"  {'─'*50}")
        print(f"  [Binary]  Acc={metrics_b['accuracy']:.4f}  "
              f"F1={metrics_b['f1']:.4f}  "
              f"Recall={metrics_b['recall']:.4f}  "
              f"AUC={metrics_b.get('roc_auc', 'N/A')}")
        print(f"  [Multi]   Acc={metrics_m['accuracy']:.4f}  "
              f"F1-macro={metrics_m['f1_macro']:.4f}  "
              f"F1-weighted={metrics_m['f1_weighted']:.4f}")

        _plot_cm(yt,   yp,   model_name, task="binary",
                 class_names=["BENIGN", "ATTACK"])
        _plot_cm(yt_m, yp_m, model_name, task="multi",
                 class_names=le.classes_)

    _plot_roc_curves(all_results)

    return summary


def plot_comparison(all_results: dict):
    rows = []
    for name, tasks in all_results.items():
        b = tasks["binary"]
        yt, yp = b["y_true"], b["y_pred"]
        f1 = f1_score(yt, yp, zero_division=0)
        acc = accuracy_score(yt, yp)
        rec = recall_score(yt, yp, zero_division=0)
        auc = roc_auc_score(yt, b["y_prob"]) if b.get("y_prob") is not None else np.nan

        m = tasks["multi"]
        f1_mac = f1_score(m["y_true"], m["y_pred"], average="macro", zero_division=0)

        rows.append(dict(Model=name, Accuracy=acc, F1=f1, Recall=rec,
                         AUC=auc, F1_macro=f1_mac,
                         Train_s=b["train_time"] + m["train_time"]))

    df = pd.DataFrame(rows).set_index("Model")

    metrics = ["Accuracy", "F1", "Recall", "AUC", "F1_macro"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(18, 5), sharey=False)

    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"]
    for ax, metric in zip(axes, metrics):
        vals = df[metric]
        bars = ax.bar(vals.index, vals.values, color=colors)
        ax.set_title(metric, fontsize=12, fontweight="bold")
        ax.set_ylim(0, 1.05)
        ax.set_xticklabels(vals.index, rotation=30, ha="right", fontsize=9)
        ax.set_ylabel("Score")
        for bar, v in zip(bars, vals.values):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width()/2, v + 0.01,
                        f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Model Comparison — CICIDS2017 IDS", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig("results/figures/model_comparison.png", dpi=150)
    plt.close(fig)
    print("\n  Saved: results/figures/model_comparison.png")

    fig2, ax2 = plt.subplots(figsize=(8, 4))
    ax2.bar(df.index, df["Train_s"].values, color=colors)
    ax2.set_title("Total Training Time per Model (seconds)")
    ax2.set_ylabel("Seconds")
    ax2.set_xticklabels(df.index, rotation=20, ha="right")
    plt.tight_layout()
    fig2.savefig("results/figures/training_time.png", dpi=150)
    plt.close(fig2)


def _plot_cm(y_true, y_pred, model_name, task, class_names):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(max(6, len(class_names)), max(5, len(class_names)-1)))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=class_names, yticklabels=class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    safe = model_name.lower().replace(" ", "_")
    ax.set_title(f"{model_name} — {task.capitalize()} Confusion Matrix")
    plt.xticks(rotation=45, ha="right", fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    plt.tight_layout()
    fig.savefig(f"results/figures/cm_{safe}_{task}.png", dpi=120)
    plt.close(fig)


def _plot_roc_curves(all_results: dict):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")

    for name, tasks in all_results.items():
        b = tasks["binary"]
        if b.get("y_prob") is not None:
            fpr, tpr, _ = roc_curve(b["y_true"], b["y_prob"])
            auc = roc_auc_score(b["y_true"], b["y_prob"])
            ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC={auc:.3f})")

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Binary Classification")
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig("results/figures/roc_curves.png", dpi=150)
    plt.close(fig)
    print("  Saved: results/figures/roc_curves.png")
