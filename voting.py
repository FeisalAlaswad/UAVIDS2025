# ============================================================
# voting.py
# ============================================================

import os
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# ============================================================
# Load Predictions
# ============================================================

def load_model_predictions(
        results_dir,
        model_names):

    predictions = []

    y_true = None

    for model in model_names:

        pred_path = os.path.join(
            results_dir,
            model,
            "y_pred.npy"
        )

        true_path = os.path.join(
            results_dir,
            model,
            "y_true.npy"
        )

        preds = np.load(pred_path)

        predictions.append(preds)

        if y_true is None:
            y_true = np.load(true_path)

    predictions = np.array(
        predictions
    )

    return predictions, y_true


# ============================================================
# Metrics
# ============================================================

def calculate_metrics(
        y_true,
        y_pred):

    return {

        "accuracy":
            accuracy_score(
                y_true,
                y_pred
            ),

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
# Majority Voting
# ============================================================

def majority_vote(predictions):

    n_samples = predictions.shape[1]

    final_preds = []

    for i in range(n_samples):

        votes = predictions[:, i]

        winner = np.bincount(
            votes
        ).argmax()

        final_preds.append(
            winner
        )

    return np.array(
        final_preds
    )


# ============================================================
# Trust Scores
# ============================================================

def compute_trust_scores(
        predictions):

    n_models = predictions.shape[0]

    majority = majority_vote(
        predictions
    )

    trust_scores = []

    for i in range(n_models):

        agreement = np.mean(
            predictions[i]
            == majority
        )

        trust_scores.append(
            agreement
        )

    trust_scores = np.array(
        trust_scores
    )

    trust_scores /= (
        trust_scores.sum()
        + 1e-10
    )

    return trust_scores


# ============================================================
# Trust Weighted Voting
# ============================================================

def trust_weighted_vote(
        predictions,
        trust_scores):

    n_samples = predictions.shape[1]

    final_preds = []

    for i in range(n_samples):

        sample_votes = predictions[:, i]

        classes = np.unique(
            sample_votes
        )

        weighted_scores = {}

        for cls in classes:

            weighted_scores[cls] = np.sum(
                trust_scores[
                    sample_votes == cls
                ]
            )

        pred = max(
            weighted_scores,
            key=weighted_scores.get
        )

        final_preds.append(pred)

    return np.array(
        final_preds
    )


# ============================================================
# Similarity Matrix
# ============================================================

def compute_similarity_matrix(
        predictions):

    n_models = predictions.shape[0]

    matrix = np.zeros(
        (n_models, n_models)
    )

    for i in range(n_models):

        for j in range(n_models):

            matrix[i, j] = np.mean(
                predictions[i]
                ==
                predictions[j]
            )

    return matrix


# ============================================================
# Collusion Detection
# ============================================================

def compute_collusion_scores(
        predictions):

    sim = compute_similarity_matrix(
        predictions
    )

    n_models = sim.shape[0]

    scores = np.zeros(
        n_models
    )

    for i in range(n_models):

        others = np.delete(
            sim[i],
            i
        )

        scores[i] = np.mean(
            others
        )

    scores = (
        scores
        - scores.min()
    ) / (
        scores.max()
        - scores.min()
        + 1e-10
    )

    return scores


# ============================================================
# Robust Voting
# ============================================================

def robust_vote(
        predictions):

    trust_scores = compute_trust_scores(
        predictions
    )

    collusion_scores = \
        compute_collusion_scores(
            predictions
        )

    weights = (
        trust_scores
        *
        (1 - collusion_scores)
    )

    weights /= (
        weights.sum()
        + 1e-10
    )

    n_samples = predictions.shape[1]

    final_preds = []

    for i in range(n_samples):

        sample_votes = predictions[:, i]

        classes = np.unique(
            sample_votes
        )

        weighted_scores = {}

        for cls in classes:

            weighted_scores[cls] = np.sum(
                weights[
                    sample_votes == cls
                ]
            )

        pred = max(
            weighted_scores,
            key=weighted_scores.get
        )

        final_preds.append(pred)

    return np.array(
        final_preds
    )


# ============================================================
# Evaluate Voting Method
# ============================================================

def evaluate_strategy(
        name,
        y_true,
        y_pred):

    metrics = calculate_metrics(
        y_true,
        y_pred
    )

    print("\n" + "=" * 60)

    print(name)

    print("=" * 60)

    for k, v in metrics.items():

        print(
            f"{k:<12}: {v:.4f}"
        )

    return metrics


# ============================================================
# Run Voting Framework
# ============================================================

def run_voting_framework(
        results_dir,
        model_names):

    predictions, y_true = \
        load_model_predictions(
            results_dir,
            model_names
        )

    majority_preds = \
        majority_vote(
            predictions
        )

    trust_scores = \
        compute_trust_scores(
            predictions
        )

    trust_preds = \
        trust_weighted_vote(
            predictions,
            trust_scores
        )

    robust_preds = \
        robust_vote(
            predictions
        )

    summary = []

    for name, preds in [

        (
            "MajorityVoting",
            majority_preds
        ),

        (
            "TrustVoting",
            trust_preds
        ),

        (
            "RobustVoting",
            robust_preds
        )

    ]:

        metrics = evaluate_strategy(
            name,
            y_true,
            preds
        )

        row = {

            "Method": name,
            "Accuracy":
                metrics["accuracy"],
            "Precision":
                metrics["precision"],
            "Recall":
                metrics["recall"],
            "F1":
                metrics["f1"]
        }

        summary.append(
            row
        )

        np.save(
            os.path.join(
                results_dir,
                f"{name}_pred.npy"
            ),
            preds
        )

    summary_df = pd.DataFrame(
        summary
    )

    summary_df.to_csv(
        os.path.join(
            results_dir,
            "voting_summary.csv"
        ),
        index=False
    )

    print("\n")
    print(summary_df)

    return summary_df
