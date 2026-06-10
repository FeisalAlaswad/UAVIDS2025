# ============================================================
# visualization.py
# ============================================================

import os
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix


# ============================================================
# Style
# ============================================================

plt.style.use("default")

FIG_DPI = 300

sns.set_context(
    "paper",
    font_scale=2.0
)


# ============================================================
# Create Directory
# ============================================================

def ensure_dir(path):

    os.makedirs(
        path,
        exist_ok=True
    )


# ============================================================
# Training Curves
# ============================================================

def plot_training_curve(model_dir):

    train_loss = np.load(
        os.path.join(
            model_dir,
            "train_loss.npy"
        )
    )

    val_loss = np.load(
        os.path.join(
            model_dir,
            "val_loss.npy"
        )
    )

    plt.figure(
        figsize=(7,5)
    )

    plt.plot(
        train_loss,
        label="Train Loss",
        linewidth=2
    )

    plt.plot(
        val_loss,
        label="Validation Loss",
        linewidth=2
    )

    plt.xlabel("Epoch", fontsize=16)
    plt.ylabel("Loss", fontsize=16)

    plt.title(
        "Training Curve",
        fontsize=18
    )

    plt.legend(fontsize=14)
    plt.tick_params(labelsize=14)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            model_dir,
            "training_curve.png"
        ),
        dpi=FIG_DPI
    )

    plt.close()


# ============================================================
# Confusion Matrix
# ============================================================

def plot_confusion_matrix(
        model_dir,
        class_names):

    y_true = np.load(
        os.path.join(
            model_dir,
            "y_true.npy"
        )
    )

    y_pred = np.load(
        os.path.join(
            model_dir,
            "y_pred.npy"
        )
    )

    cm = confusion_matrix(
        y_true,
        y_pred
    )

    plt.figure(
        figsize=(8,6)
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        annot_kws={"size": 16}
    )

    plt.xlabel(
        "Predicted",
        fontsize=16
    )

    plt.ylabel(
        "Actual",
        fontsize=16
    )

    plt.title(
        "Confusion Matrix",
        fontsize=18
    )

    plt.tick_params(labelsize=14)
    plt.xticks(rotation=0)
    plt.yticks(rotation=0)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            model_dir,
            "confusion_matrix.png"
        ),
        dpi=FIG_DPI
    )

    plt.close()


# ============================================================
# Per Class Metrics
# ============================================================

def plot_per_class_metrics(
        model_dir):

    df = pd.read_csv(
        os.path.join(
            model_dir,
            "per_class_metrics.csv"
        )
    )

    plt.figure(
        figsize=(10,5)
    )

    x = np.arange(len(df))

    width = 0.25

    plt.bar(
        x-width,
        df["Precision"],
        width,
        label="Precision"
    )

    plt.bar(
        x,
        df["Recall"],
        width,
        label="Recall"
    )

    plt.bar(
        x+width,
        df["F1"],
        width,
        label="F1"
    )

    plt.xticks(
        x,
        df["Class"],
        rotation=0,
        fontsize=14
    )

    plt.ylabel("Score", fontsize=16)

    plt.title(
        "Per-Class Performance",
        fontsize=18
    )

    plt.legend(fontsize=14)
    plt.tick_params(labelsize=14)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            model_dir,
            "per_class_metrics.png"
        ),
        dpi=FIG_DPI
    )

    plt.close()


# ============================================================
# Overall Metrics
# ============================================================

def plot_overall_metrics(
        model_dir):

    metrics = pd.read_json(
        os.path.join(
            model_dir,
            "metrics.json"
        ),
        typ="series"
    )

    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "f1"
    ]

    values = [
        metrics[m]
        for m in metric_names
    ]

    plt.figure(
        figsize=(6,4)
    )

    plt.bar(
        metric_names,
        values
    )

    plt.ylim(
        0,
        1.0
    )

    plt.ylabel("Score", fontsize=16)

    plt.title(
        "Overall Metrics",
        fontsize=18
    )

    plt.xticks(rotation=0, fontsize=14)
    plt.tick_params(labelsize=14)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            model_dir,
            "overall_metrics.png"
        ),
        dpi=FIG_DPI
    )

    plt.close()


# ============================================================
# Generate All Figures
# ============================================================

def generate_model_figures(
        model_dir,
        class_names):

    print(
        f"Generating figures for "
        f"{os.path.basename(model_dir)}"
    )

    plot_training_curve(
        model_dir
    )

    plot_confusion_matrix(
        model_dir,
        class_names
    )

    plot_per_class_metrics(
        model_dir
    )

    plot_overall_metrics(
        model_dir
    )


# ============================================================
# Benchmark Comparison Figure
# ============================================================

def plot_model_comparison(
        results_dir):

    summary = pd.read_csv(
        os.path.join(
            results_dir,
            "benchmark_summary.csv"
        )
    )

    plt.figure(
        figsize=(10,6)
    )

    x = np.arange(
        len(summary)
    )

    width = 0.20

    plt.bar(
        x-width*1.5,
        summary["Accuracy"],
        width,
        label="Accuracy"
    )

    plt.bar(
        x-width/2,
        summary["Precision"],
        width,
        label="Precision"
    )

    plt.bar(
        x+width/2,
        summary["Recall"],
        width,
        label="Recall"
    )

    plt.bar(
        x+width*1.5,
        summary["F1"],
        width,
        label="F1"
    )

    plt.xticks(
        x,
        summary["Model"],
        rotation=0,
        fontsize=14
    )

    plt.ylim(
        0,
        1.0
    )

    plt.ylabel(
        "Score",
        fontsize=16
    )

    plt.title(
        "Model Benchmark Comparison",
        fontsize=18
    )

    plt.legend(fontsize=14)
    plt.tick_params(labelsize=14)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            results_dir,
            "model_comparison.png"
        ),
        dpi=FIG_DPI
    )

    plt.close()


# ============================================================
# Ranking Figure
# ============================================================

def plot_ranking_chart(
        results_dir):

    summary = pd.read_csv(
        os.path.join(
            results_dir,
            "benchmark_summary.csv"
        )
    )

    summary = summary.sort_values(
        "F1",
        ascending=False
    )

    plt.figure(
        figsize=(8,5)
    )

    plt.barh(
        summary["Model"],
        summary["F1"]
    )

    plt.xlabel(
        "F1 Score",
        fontsize=16
    )

    plt.title(
        "Model Ranking",
        fontsize=18
    )

    plt.tick_params(labelsize=14)
    plt.yticks(rotation=0)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            results_dir,
            "ranking_chart.png"
        ),
        dpi=FIG_DPI
    )

    plt.close()


# ============================================================
# Full Visualization Pipeline
# ============================================================

def create_all_visualizations(
        results_dir,
        class_names):

    for model_name in os.listdir(
            results_dir):

        model_dir = os.path.join(
            results_dir,
            model_name
        )

        if not os.path.isdir(
                model_dir):
            continue

        generate_model_figures(
            model_dir,
            class_names
        )

    plot_model_comparison(
        results_dir
    )

    plot_ranking_chart(
        results_dir
    )

    print(
        "\nAll figures saved."
    )