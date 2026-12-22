
import pytest

from src.feature_extraction import extract_features_from_run


def make_fake_run(total_epochs):
    """Create a small synthetic telemetry record."""

    epochs = []

    for i in range(total_epochs):
        epochs.append({
            "epoch": i + 1,
            "train_loss": 2.0 - (i * 0.01),
            "val_loss": 2.2 - (i * 0.01),
            "train_acc": 0.7 + (i * 0.005),
            "val_acc": 0.68 + (i * 0.005),
            "batch_loss_std": 0.1,
            "grad_norms": [0.3, 0.4, 0.5],
            "dead_fraction": 0.0
        })

    return {
        "scenario": "healthy",
        "seed": 42,
        "telemetry": {
            "epochs": epochs,
            "step0": {
                "grad_norms": [0.2, 0.3, 0.4],
                "dead_fraction": 0.0
            },
            "diverged": False
        }
    }


def test_30_epoch_run_uses_six_epochs():
    run = make_fake_run(30)

    features = extract_features_from_run(run)

    expected = sum(
        run["telemetry"]["epochs"][i]["train_loss"]
        for i in range(6)
    ) / 6

    assert features["mean_train_loss"] == pytest.approx(expected)


def test_60_epoch_run_uses_twelve_epochs():
    run = make_fake_run(60)

    features = extract_features_from_run(run)

    expected = sum(
        run["telemetry"]["epochs"][i]["train_loss"]
        for i in range(12)
    ) / 12

    assert features["mean_train_loss"] == pytest.approx(expected)


def test_one_epoch_run_is_rejected():
    run = make_fake_run(1)

    with pytest.raises(ValueError):
        extract_features_from_run(run)
