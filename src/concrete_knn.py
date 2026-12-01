"""Concrete compressive strength classification using KNN from scratch and scikit-learn."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class EvaluationResult:
    """Stores classification metrics for a trained or evaluated model."""

    model_name: str
    accuracy: float
    confusion: list[list[int]]


def euclidean_distance(a: Iterable[float], b: Iterable[float]) -> float:
    """Compute Euclidean distance between two numeric feature vectors."""
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


class ScratchKNNClassifier:
    """K-Nearest Neighbors classifier implemented from scratch."""

    def __init__(self, k: int = 5) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = k
        self._x_train: np.ndarray | None = None
        self._y_train: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "ScratchKNNClassifier":
        """Store normalized training features and binary labels."""
        self._x_train = np.asarray(x, dtype=float)
        self._y_train = np.asarray(y)
        return self

    def predict_one(self, sample: Iterable[float]) -> int:
        """Predict label for a single sample by majority vote of k nearest neighbors."""
        if self._x_train is None or self._y_train is None:
            raise RuntimeError("Model must be fitted before calling predict_one.")
        distances = [
            (euclidean_distance(sample, row), label)
            for row, label in zip(self._x_train, self._y_train)
        ]
        distances.sort(key=lambda item: item[0])
        top_labels = [label for _, label in distances[: self.k]]
        return int(Counter(top_labels).most_common(1)[0][0])

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict labels for a batch of samples."""
        return np.array([self.predict_one(row) for row in np.asarray(x, dtype=float)])


def load_concrete_dataset(threshold_mpa: float = 35.0) -> tuple[np.ndarray, np.ndarray]:
    """Load Concrete Compressive Strength (OpenML 4353) and binarize by MPa threshold."""
    dataset = fetch_openml(data_id=4353, as_frame=True, parser="auto")
    df = dataset.frame.dropna().copy()
    target_col = df.columns[-1]
    x = df.iloc[:, :-1].to_numpy(dtype=float)
    y = (df[target_col].to_numpy(dtype=float) >= threshold_mpa).astype(int)
    return x, y


def evaluate_models(
    x: np.ndarray,
    y: np.ndarray,
    k: int = 5,
    test_size: float = 0.2,
    random_state: int = 42,
) -> list[EvaluationResult]:
    """Train and evaluate Scratch KNN, scikit-learn KNN, and Random Forest."""
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state, stratify=y
    )
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    models = {
        f"ScratchKNN (k={k})": ScratchKNNClassifier(k=k),
        f"ScikitLearn KNN (k={k})": KNeighborsClassifier(n_neighbors=k),
        "RandomForestClassifier": RandomForestClassifier(n_estimators=150, random_state=random_state),
    }

    results: list[EvaluationResult] = []
    for name, model in models.items():
        if isinstance(model, RandomForestClassifier):
            model.fit(x_train, y_train)
            preds = model.predict(x_test)
        else:
            model.fit(x_train_scaled, y_train)
            preds = model.predict(x_test_scaled)
        acc = float(accuracy_score(y_test, preds))
        cm = confusion_matrix(y_test, preds).tolist()
        results.append(EvaluationResult(model_name=name, accuracy=acc, confusion=cm))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Concrete strength classification benchmark.")
    parser.add_argument("--k", type=int, default=5, help="Number of neighbors for KNN.")
    parser.add_argument("--threshold", type=float, default=35.0, help="High-strength threshold in MPa.")
    args = parser.parse_args()

    x, y = load_concrete_dataset(threshold_mpa=args.threshold)
    results = evaluate_models(x, y, k=args.k)
    print(f"Dataset samples: {len(y)} | High-strength ratio: {y.mean():.2%}")
    for res in results:
        print(f"- {res.model_name}: accuracy={res.accuracy:.4f} | confusion={res.confusion}")


if __name__ == "__main__":
    main()
