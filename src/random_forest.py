from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold


def train_random_forest_cv(X, metadata):
    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    oof_predictions = [0] * len(X)
    oof_probabilities = [0.0] * len(X)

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

        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, y_train)

        oof_predictions[test_idx] = model.predict(X_test)
        oof_probabilities[test_idx] = (
            model.predict_proba(X_test)[:, 1]
        )

        print(f"Fold {fold + 1} completed")

    return oof_predictions, oof_probabilities
