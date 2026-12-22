
import numpy as np
import pandas as pd


def inspect_telemetry(records):
    """
    Inspect basic properties of the telemetry dataset.

    Args:
        records: List of training-run dictionaries.

    Returns:
        A DataFrame containing run-level information.
    """

    rows = []

    for run_id, record in enumerate(records):

        epochs = record["telemetry"]["epochs"]

        rows.append({
            "run_id": run_id,
            "scenario": record["scenario"],
            "seed": record["seed"],
            "epoch_count": len(epochs),
            "diverged": record["telemetry"]["diverged"]
        })

    return pd.DataFrame(rows)


def inspect_missing_values(dataframe):
    """
    Report missing and infinite numerical values.
    """

    missing = dataframe.isnull().sum()

    numeric_data = dataframe.select_dtypes(
        include=np.number
    )

    infinite = np.isinf(numeric_data).sum()

    return pd.DataFrame({
        "missing_values": missing,
        "infinite_values": infinite
    })
