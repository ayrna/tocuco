import importlib.util
from pathlib import Path

import numpy as np
import pytest
from dlordinal.metrics import ranked_probability_score
from sklearn.ensemble import RandomForestClassifier

# The experiments package imports skorch and remayn, so load the module
# by path.
METRICS_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments_with_slurm"
    / "experiments"
    / "utils"
    / "metrics.py"
)
spec = importlib.util.spec_from_file_location("tocuco_metrics", METRICS_PATH)
metrics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)


@pytest.fixture(scope="module")
def data():
    rng = np.random.RandomState(0)
    y = rng.randint(0, 4, size=200)
    X = rng.normal(size=(200, 3)) + y[:, None]
    return X, y


def test_one_hot_probabilities_give_zero_rps():
    y = np.array([0, 1, 2, 3, 1, 2])
    probabilities = np.eye(4)[y]
    assert metrics.compute_metrics(y, probabilities)["RPS"] == pytest.approx(0.0)


def test_rps_matches_dlordinal_for_random_forest_probabilities(data):
    X, y = data
    probabilities = RandomForestClassifier(random_state=0).fit(X, y).predict_proba(X)
    expected = ranked_probability_score(y, probabilities)
    assert metrics.compute_metrics(y, probabilities)["RPS"] == pytest.approx(expected)


def test_outputs_to_probabilities_keeps_probabilities():
    probabilities = np.array([[0.7, 0.2, 0.1], [0.0, 0.5, 0.5]])
    np.testing.assert_array_equal(
        metrics.outputs_to_probabilities(probabilities), probabilities
    )


def test_outputs_to_probabilities_applies_softmax_to_logits():
    logits = np.array([[2.0, 0.0, -1.0], [0.5, 0.5, 3.0]])
    expected = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    np.testing.assert_allclose(metrics.outputs_to_probabilities(logits), expected)


def test_compute_metrics_from_outputs_matches_dlordinal_for_logits():
    y = np.array([0, 1, 2, 2, 1])
    logits = np.array(
        [
            [3.0, 0.0, -2.0],
            [0.0, 2.0, 0.5],
            [-1.0, 0.0, 2.5],
            [1.0, 1.0, 1.5],
            [2.0, 0.0, 0.0],
        ]
    )
    probabilities = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    expected = ranked_probability_score(y, probabilities)
    assert metrics.compute_metrics_from_outputs(y, logits)["RPS"] == pytest.approx(
        expected
    )


def test_compute_metrics_from_outputs_keeps_probabilities(data):
    X, y = data
    probabilities = RandomForestClassifier(random_state=0).fit(X, y).predict_proba(X)
    assert metrics.compute_metrics_from_outputs(y, probabilities)[
        "RPS"
    ] == pytest.approx(ranked_probability_score(y, probabilities))
