import math

import numpy as np
import pytest

from _model_mlp_clm import MLPCLMClassifier
from _model_mlp_softmax import MLPClassifier
from _model_mlp_triangular import MLPTriangularClassifier

N_CLASSES = 4
# Upper bound of max(softmax(p)) for any probability vector p over K classes.
SOFTMAX_OF_PROBABILITIES_BOUND = math.e / (math.e + N_CLASSES - 1)

ESTIMATORS = {
    "softmax": lambda: MLPClassifier(
        n_hidden_units=16,
        learning_rate=0.05,
        class_weights="balanced",
        max_iter=300,
        random_state=0,
    ),
    "clm": lambda: MLPCLMClassifier(
        n_hidden_units=16,
        learning_rate=0.05,
        class_weights="balanced",
        max_iter=300,
        random_state=0,
    ),
    "triangular": lambda: MLPTriangularClassifier(
        n_hidden_units=16,
        learning_rate=0.05,
        class_weights="balanced",
        max_iter=300,
        random_state=0,
    ),
}


@pytest.fixture(scope="module")
def data():
    rng = np.random.RandomState(0)
    y = np.repeat(np.arange(N_CLASSES), 40)
    X = rng.normal(scale=0.1, size=(len(y), 2)) + 3.0 * y[:, None]
    return X, y


@pytest.fixture(scope="module", params=sorted(ESTIMATORS))
def fitted(request, data):
    X, y = data
    return ESTIMATORS[request.param]().fit(X, y), X


def test_predict_proba_is_not_softmax_of_probabilities(fitted):
    model, X = fitted
    assert model.predict_proba(X).max(axis=1).max() > SOFTMAX_OF_PROBABILITIES_BOUND


def test_predict_proba_rows_sum_to_one(fitted):
    model, X = fitted
    np.testing.assert_allclose(model.predict_proba(X).sum(axis=1), 1.0, atol=1e-5)


def test_predict_is_argmax_of_predict_proba(fitted):
    model, X = fitted
    np.testing.assert_array_equal(
        model.predict(X), np.argmax(model.predict_proba(X), axis=1)
    )
