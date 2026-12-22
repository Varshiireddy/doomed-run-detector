
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def train_logistic_regression_cv(X, metadata):

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    oof_predictions = np.zeros(len(X), dtype=int)
    oof_probabilities = np.zeros(len(X))

    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(
            X,
            metadata["label"],
            groups=metadata["seed"]
        )
    ):

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = metadata.iloc[train_idx]["label"]

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=42
            ))
        ])

        model.fit(X_train, y_train)

        oof_predictions[test_idx] = model.predict(X_test)

        oof_probabilities[test_idx] = (
            model.predict_proba(X_test)[:, 1]
        )

        print(f"Fold {fold + 1} completed")

    return oof_predictions, oof_probabilities
