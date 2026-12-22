
import numpy as np
import pandas as pd


def extract_features_from_run(record):
    """
    Extract features using only the first 20% of
    a training run's available telemetry.

    This function is intended for runs with enough
    epochs to complete the observation window.
    """

    telemetry = record["telemetry"]
    epochs = telemetry["epochs"]

    total_epochs = len(epochs)

    if total_epochs < 2:
        raise ValueError(
            "Run is too short for the early prediction experiment."
        )

    early_count = max(1, int(total_epochs * 0.20))
    early_epochs = epochs[:early_count]

    train_loss = np.array([
        e["train_loss"] for e in early_epochs
    ])

    val_loss = np.array([
        e["val_loss"] for e in early_epochs
    ])

    train_acc = np.array([
        e["train_acc"] for e in early_epochs
    ])

    val_acc = np.array([
        e["val_acc"] for e in early_epochs
    ])

    gradients = np.array([
        g
        for e in early_epochs
        for g in e["grad_norms"]
    ])

    def calculate_slope(values):
        if len(values) < 2:
            return 0.0

        if not np.all(np.isfinite(values)):
            return np.nan

        return np.polyfit(
            np.arange(len(values)), values, 1
        )[0]

    step0 = telemetry["step0"]

    features = {
        "mean_train_loss": np.mean(train_loss),
        "mean_val_loss": np.mean(val_loss),
        "train_loss_slope": calculate_slope(train_loss),
        "val_loss_slope": calculate_slope(val_loss),
        "mean_train_acc": np.mean(train_acc),
        "mean_val_acc": np.mean(val_acc),
        "loss_gap": np.mean(val_loss - train_loss),
        "mean_batch_loss_std": np.mean([
            e["batch_loss_std"] for e in early_epochs
        ]),
        "mean_gradient_norm": np.mean(gradients),
        "max_gradient_norm": np.max(gradients),
        "mean_dead_fraction": np.mean([
            e["dead_fraction"] for e in early_epochs
        ]),
        "initial_mean_gradient": np.mean(
            step0["grad_norms"]
        ),
        "initial_dead_fraction": step0["dead_fraction"]
    }

    return features


def build_feature_dataset(records):
    """
    Build a feature matrix and associated metadata
    for eligible training runs.
    """

    feature_rows = []
    metadata_rows = []

    for run_id, record in enumerate(records):

        epochs = record["telemetry"]["epochs"]

        if len(epochs) < 2:
            continue

        features = extract_features_from_run(record)

        feature_rows.append(features)

        metadata_rows.append({
            "run_id": run_id,
            "scenario": record["scenario"],
            "seed": record["seed"],
            "label": int(record["scenario"] != "healthy")
        })

    X = pd.DataFrame(feature_rows)
    metadata = pd.DataFrame(metadata_rows)

    return X, metadata
