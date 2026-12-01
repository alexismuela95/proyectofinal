"""Unit tests for concrete compressive strength KNN classification."""

import numpy as np

from src.concrete_knn import ScratchKNNClassifier, euclidean_distance, evaluate_models


def test_euclidean_distance() -> None:
    assert euclidean_distance([0.0, 0.0], [3.0, 4.0]) == 5.0


def test_scratch_knn_matches_expected_clusters() -> None:
    rng = np.random.default_rng(42)
    low = rng.normal(loc=0.0, scale=0.3, size=(30, 4))
    high = rng.normal(loc=5.0, scale=0.3, size=(30, 4))
    x = np.vstack([low, high])
    y = np.array([0] * 30 + [1] * 30)

    results = evaluate_models(x, y, k=3, test_size=0.25, random_state=42)
    assert len(results) == 3
    for res in results:
        assert res.accuracy >= 0.95


def test_scratch_knn_predicts_single_sample() -> None:
    clf = ScratchKNNClassifier(k=1).fit(np.array([[0.0, 0.0], [10.0, 10.0]]), np.array([0, 1]))
    assert clf.predict_one([0.2, 0.1]) == 0
    assert clf.predict_one([9.8, 9.9]) == 1
