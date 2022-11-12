"""Model training pipeline."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.datasets import make_classification
import joblib
import json


def train_and_save():
    X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")

    model.fit(X, y)
    joblib.dump(model, "models/model.joblib")

    metadata = {
        "model_type": "RandomForestClassifier",
        "cv_accuracy_mean": float(scores.mean()),
        "cv_accuracy_std": float(scores.std()),
        "n_features": 20,
    }
    with open("models/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Model saved. CV Accuracy: {scores.mean():.4f} (+/- {scores.std():.4f})")


if __name__ == "__main__":
    train_and_save()
