# ============================================================
# data_loader.py
# UAV Intrusion Detection Dataset Loader
# ============================================================

import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


# ============================================================
# Load Dataset
# ============================================================

def load_dataset(csv_path):

    df = pd.read_csv(csv_path)

    print("=" * 60)
    print("Dataset Loaded")
    print("=" * 60)
    print("Shape:", df.shape)
    print(df.head())

    return df


# ============================================================
# Encode Dataset
# ============================================================

def preprocess_dataframe(df):

    data = df.copy()

    # remove FlowID
    if "FlowID" in data.columns:
        data = data.drop(columns=["FlowID"])

    categorical_columns = [
        "SrcAddr",
        "DstAddr",
        "Protocol"
    ]

    encoders = {}

    for col in categorical_columns:

        if col in data.columns:

            le = LabelEncoder()

            data[col] = le.fit_transform(
                data[col].astype(str)
            )

            encoders[col] = le

    label_encoder = LabelEncoder()

    y = label_encoder.fit_transform(
        data["label"].astype(str)
    )

    X = data.drop(columns=["label"])

    feature_names = X.columns.tolist()

    X = X.values.astype(np.float32)

    print("\nClasses:")
    print(
        dict(
            zip(
                label_encoder.classes_,
                range(len(label_encoder.classes_))
            )
        )
    )

    return (
        X,
        y,
        feature_names,
        label_encoder,
        encoders
    )


# ============================================================
# Classical ML Split
# ============================================================

def create_tabular_split(
        X,
        y,
        test_size=0.20,
        random_state=42):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test
    )


# ============================================================
# Build Sequences
# ============================================================

def create_sequences(
        X,
        y,
        seq_len=10):

    X_seq = []
    y_seq = []

    for i in range(len(X) - seq_len):

        X_seq.append(
            X[i:i + seq_len]
        )

        y_seq.append(
            y[i + seq_len]
        )

    X_seq = np.asarray(
        X_seq,
        dtype=np.float32
    )

    y_seq = np.asarray(
        y_seq,
        dtype=np.int64
    )

    print("\nSequence Shape:", X_seq.shape)

    return X_seq, y_seq


# ============================================================
# Sequence Train / Val / Test Split
# ============================================================

def create_sequence_split(
        X_seq,
        y_seq,
        random_state=42):

    X_train, X_temp, y_train, y_temp = train_test_split(
        X_seq,
        y_seq,
        test_size=0.30,
        stratify=y_seq,
        random_state=random_state
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=random_state
    )

    return (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    )


# ============================================================
# Scale Sequence Data
# ============================================================

def scale_sequences(
        X_train,
        X_val,
        X_test):

    scaler = StandardScaler()

    scaler.fit(
        X_train.reshape(
            -1,
            X_train.shape[-1]
        )
    )

    def transform(data):

        shape = data.shape

        data = scaler.transform(
            data.reshape(
                -1,
                shape[-1]
            )
        )

        return data.reshape(shape)

    X_train = transform(X_train).astype(np.float32)
    X_val = transform(X_val).astype(np.float32)
    X_test = transform(X_test).astype(np.float32)

    return (
        X_train,
        X_val,
        X_test,
        scaler
    )


# ============================================================
# Complete Pipeline for Deep Models
# ============================================================

def prepare_sequence_dataset(
        csv_path,
        seq_len=10):

    df = load_dataset(csv_path)

    X, y, features, label_encoder, encoders = \
        preprocess_dataframe(df)

    X_seq, y_seq = create_sequences(
        X,
        y,
        seq_len
    )

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = create_sequence_split(
        X_seq,
        y_seq
    )

    (
        X_train,
        X_val,
        X_test,
        scaler
    ) = scale_sequences(
        X_train,
        X_val,
        X_test
    )

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "feature_names": features,
        "label_encoder": label_encoder,
        "num_classes": len(label_encoder.classes_),
        "input_dim": X_train.shape[-1]
    }


# ============================================================
# Complete Pipeline for Classical ML
# ============================================================

def prepare_tabular_dataset(csv_path):

    df = load_dataset(csv_path)

    X, y, features, label_encoder, encoders = \
        preprocess_dataframe(df)

    X_train, X_test, y_train, y_test = \
        create_tabular_split(X, y)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": features,
        "label_encoder": label_encoder,
        "num_classes": len(label_encoder.classes_)
    }