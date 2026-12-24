import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.tree import plot_tree


def save_eda_pairplot(df, out_path):
    sns.pairplot(
        df.drop(columns=["target"]),
        hue="target_name",
        palette="husl",
        diag_kind="kde",
    )
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close("all")


def save_confusion_matrix(cm, target_names, title, out_path):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        np.array(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_tree_plot(model, feature_names, target_names, out_path):
    fig, ax = plt.subplots(figsize=(16, 9))
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=target_names,
        filled=True,
        rounded=True,
        fontsize=9,
        ax=ax,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_loss_curve(loss_curve, out_path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(loss_curve) + 1), loss_curve, marker="o", markersize=3)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Training loss")
    ax.set_title("MLP Training Loss Curve")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_model_comparison(metrics_dict, out_path):
    names = list(metrics_dict.keys())
    metric_keys = [
        "accuracy",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
    ]
    labels = ["Accuracy", "Precision", "Recall", "F1"]
    x = np.arange(len(metric_keys))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, name in enumerate(names):
        values = [metrics_dict[name][k] for k in metric_keys]
        offset = (i - (len(names) - 1) / 2) * width
        bars = ax.bar(x + offset, values, width, label=name)
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("Decision Tree vs MLP on Iris Test Set")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
