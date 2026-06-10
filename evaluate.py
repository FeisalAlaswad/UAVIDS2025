# ============================================================
# evaluate.py
# ============================================================

import os
import json
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)

# ============================================================
# Metrics
# ============================================================

def compute_metrics(y_true, y_pred):

    return {

        "accuracy":
            accuracy_score(y_true, y_pred),

        "precision":
            precision_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            ),

        "recall":
            recall_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            ),

        "f1":
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
    }


# ============================================================
# Classification Report
# ============================================================

def save_classification_report(
        y_true,
        y_pred,
        class_names,
        output_path):

    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        output_path,
        index=True
    )

    return report_df


# ============================================================
# Confusion Matrix
# ============================================================

def save_confusion_matrix(
        y_true,
        y_pred,
        class_names,
        output_path):

    cm = confusion_matrix(
        y_true,
        y_pred
    )

    cm_df = pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names
    )

    cm_df.to_csv(
        output_path
    )

    return cm_df


# ============================================================
# Per Class Metrics
# ============================================================

def save_per_class_metrics(
        y_true,
        y_pred,
        class_names,
        output_path):

    precision, recall, f1, support = \
        precision_recall_fscore_support(
            y_true,
            y_pred,
            zero_division=0
        )

    df = pd.DataFrame({

        "Class":
            class_names,

        "Precision":
            precision,

        "Recall":
            recall,

        "F1":
            f1,

        "Support":
            support
    })

    df.to_csv(
        output_path,
        index=False
    )

    return df


# ============================================================
# Evaluate One Model
# ============================================================

def evaluate_model_folder(
        model_dir,
        class_names):

    print("\n" + "=" * 70)
    print(model_dir)
    print("=" * 70)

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

    metrics = compute_metrics(
        y_true,
        y_pred
    )

    save_classification_report(
        y_true,
        y_pred,
        class_names,
        os.path.join(
            model_dir,
            "classification_report.csv"
        )
    )

    save_confusion_matrix(
        y_true,
        y_pred,
        class_names,
        os.path.join(
            model_dir,
            "confusion_matrix.csv"
        )
    )

    save_per_class_metrics(
        y_true,
        y_pred,
        class_names,
        os.path.join(
            model_dir,
            "per_class_metrics.csv"
        )
    )

    with open(
            os.path.join(
                model_dir,
                "metrics.json"
            ),
            "w") as f:

        json.dump(
            metrics,
            f,
            indent=4
        )

    print(metrics)

    return metrics


# ============================================================
# Evaluate All Models
# ============================================================

def evaluate_all_models(
        results_dir,
        class_names):

    summary_rows = []

    model_names = sorted(
        os.listdir(results_dir)
    )

    for model_name in model_names:

        model_dir = os.path.join(
            results_dir,
            model_name
        )

        if not os.path.isdir(model_dir):
            continue

        metrics = evaluate_model_folder(
            model_dir,
            class_names
        )

        summary_rows.append({

            "Model":
                model_name,

            "Accuracy":
                metrics["accuracy"],

            "Precision":
                metrics["precision"],

            "Recall":
                metrics["recall"],

            "F1":
                metrics["f1"]
        })

    summary_df = pd.DataFrame(
        summary_rows
    )

    summary_df = summary_df.sort_values(
        "F1",
        ascending=False
    )

    summary_df.to_csv(
        os.path.join(
            results_dir,
            "benchmark_summary.csv"
        ),
        index=False
    )

    print("\n")
    print(summary_df)

    return summary_df


# ============================================================
# Load Metrics
# ============================================================

def load_summary(results_dir):

    path = os.path.join(
        results_dir,
        "benchmark_summary.csv"
    )

    return pd.read_csv(path)


# ============================================================
# Pretty Print
# ============================================================

def print_summary(results_dir):

    df = load_summary(
        results_dir
    )

    print("\n")
    print("=" * 80)
    print("FINAL BENCHMARK RESULTS")
    print("=" * 80)
    print(df)
    print("=" * 80)
