# ============================================================
# train.py
# Unified Training Pipeline
# ============================================================

import os
import time
import random
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# Device
# ============================================================

def get_device():

    return torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )


# ============================================================
# Torch Dataset Conversion
# ============================================================

def to_tensor(X, y, device):

    X_t = torch.tensor(
        X,
        dtype=torch.float32
    ).to(device)

    y_t = torch.tensor(
        y,
        dtype=torch.long
    ).to(device)

    return X_t, y_t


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
# Evaluation
# ============================================================

def evaluate_model(
        model,
        X,
        y):

    model.eval()

    with torch.no_grad():

        logits = model(X)

        preds = torch.argmax(
            logits,
            dim=1
        )

    preds = preds.cpu().numpy()
    y_true = y.cpu().numpy()

    metrics = calculate_metrics(
        y_true,
        preds
    )

    return metrics, preds


# ============================================================
# Training Loop
# ============================================================

def train_single_model(
        model,
        model_name,
        X_train,
        y_train,
        X_val,
        y_val,
        save_dir="results",
        epochs=40,
        batch_size=128,
        lr=5e-4,
        patience=6):

    print("\n" + "=" * 70)
    print(f"Training {model_name}")
    print("=" * 70)

    os.makedirs(
        save_dir,
        exist_ok=True
    )

    model_dir = os.path.join(
        save_dir,
        model_name
    )

    os.makedirs(
        model_dir,
        exist_ok=True
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=1e-4
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3
    )

    history = {

        "train_loss": [],
        "val_loss": []
    }

    best_val_loss = np.inf
    best_state = None

    bad_epochs = 0

    start_time = time.time()

    for epoch in range(epochs):

        model.train()

        permutation = torch.randperm(
            X_train.size(0)
        )

        epoch_loss = 0.0

        for i in range(
                0,
                X_train.size(0),
                batch_size):

            idx = permutation[
                i:i+batch_size
            ]

            X_batch = X_train[idx]
            y_batch = y_train[idx]

            optimizer.zero_grad()

            logits = model(
                X_batch
            )

            loss = criterion(
                logits,
                y_batch
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0
            )

            optimizer.step()

            epoch_loss += (
                loss.item()
                * len(idx)
            )

        train_loss = (
            epoch_loss
            / X_train.size(0)
        )

        model.eval()

        with torch.no_grad():

            val_logits = model(
                X_val
            )

            val_loss = criterion(
                val_logits,
                y_val
            ).item()

        scheduler.step(
            val_loss
        )

        history["train_loss"].append(
            train_loss
        )

        history["val_loss"].append(
            val_loss
        )

        print(
            f"Epoch {epoch+1:03d} | "
            f"Train {train_loss:.4f} | "
            f"Val {val_loss:.4f}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            best_state = {

                k: v.cpu().clone()
                for k, v
                in model.state_dict().items()
            }

            bad_epochs = 0

        else:

            bad_epochs += 1

            if bad_epochs >= patience:

                print(
                    "Early stopping."
                )

                break

    elapsed = (
        time.time()
        - start_time
    )

    print(
        f"Training Time: "
        f"{elapsed:.2f} sec"
    )

    model.load_state_dict(
        best_state
    )

    checkpoint_path = os.path.join(
        model_dir,
        "best_model.pth"
    )

    torch.save(
        model.state_dict(),
        checkpoint_path
    )

    np.save(
        os.path.join(
            model_dir,
            "train_loss.npy"
        ),
        np.array(
            history["train_loss"]
        )
    )

    np.save(
        os.path.join(
            model_dir,
            "val_loss.npy"
        ),
        np.array(
            history["val_loss"]
        )
    )

    print(
        f"Saved: {checkpoint_path}"
    )

    return model, history


# ============================================================
# Train + Evaluate
# ============================================================

def train_and_evaluate(
        model,
        model_name,
        dataset,
        save_dir="results"):

    device = get_device()

    model = model.to(device)

    X_train, y_train = to_tensor(
        dataset["X_train"],
        dataset["y_train"],
        device
    )

    X_val, y_val = to_tensor(
        dataset["X_val"],
        dataset["y_val"],
        device
    )

    X_test, y_test = to_tensor(
        dataset["X_test"],
        dataset["y_test"],
        device
    )

    model, history = train_single_model(
        model=model,
        model_name=model_name,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        save_dir=save_dir
    )

    metrics, preds = evaluate_model(
        model,
        X_test,
        y_test
    )

    print("\nTest Results")

    print(
        f"Accuracy : "
        f"{metrics['accuracy']:.4f}"
    )

    print(
        f"Precision: "
        f"{metrics['precision']:.4f}"
    )

    print(
        f"Recall   : "
        f"{metrics['recall']:.4f}"
    )

    print(
        f"F1       : "
        f"{metrics['f1']:.4f}"
    )

    model_dir = os.path.join(
        save_dir,
        model_name
    )

    np.save(
        os.path.join(
            model_dir,
            "y_true.npy"
        ),
        dataset["y_test"]
    )

    np.save(
        os.path.join(
            model_dir,
            "y_pred.npy"
        ),
        preds
    )

    return {

        "model": model,
        "history": history,
        "metrics": metrics,
        "predictions": preds
    }


# ============================================================
# Benchmark Runner
# ============================================================

def benchmark_models(
        models_dict,
        dataset,
        save_dir="results"):

    results = {}

    for name, model in models_dict.items():

        output = train_and_evaluate(
            model=model,
            model_name=name,
            dataset=dataset,
            save_dir=save_dir
        )

        results[name] = output

    return results