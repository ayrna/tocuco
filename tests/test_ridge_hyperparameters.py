import ast
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.linear_model import RidgeClassifierCV
from sklearn.model_selection import GridSearchCV, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
# The experiments package imports skorch and remayn, so load the module
# by path.
RIDGE_PATH = (
    ROOT
    / "experiments_with_slurm"
    / "experiments"
    / "classification"
    / "ridgeclassifier.py"
)
spec = importlib.util.spec_from_file_location("tocuco_ridge", RIDGE_PATH)
ridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ridge)


@pytest.fixture(scope="module")
def data():
    rng = np.random.RandomState(0)
    y = np.repeat(np.arange(3), 30)
    X = rng.normal(size=(len(y), 4)) + y[:, None] + 5.0
    return X, y


def baseline_ridge_param_grid():
    """Return the Ridge param_grid of baseline_experiments.py.

    The script downloads the dataset when imported, so the grid is
    evaluated from its source.
    """
    tree = ast.parse((ROOT / "baseline_experiments.py").read_text())
    assigned = {
        node.targets[0].id: node.value
        for node in tree.body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    }
    namespace = {
        name: ast.literal_eval(value)
        for name, value in assigned.items()
        if isinstance(value, ast.List)
    }
    models = assigned["MODELS"]
    ridge_search = next(
        value
        for key, value in zip(models.keys, models.values)
        if isinstance(key, ast.Constant) and key.value == "Ridge"
    )
    grid = next(kw.value for kw in ridge_search.keywords if kw.arg == "param_grid")
    return eval(compile(ast.Expression(grid), "<grid>", "eval"), namespace)


def test_fit_intercept_false_gives_zero_intercept(data):
    X, y = data
    model = ridge.RidgeClassifier(num_classes=3, fit_intercept=False).fit(X, y)
    np.testing.assert_array_equal(model.model_.intercept_, 0.0)


def test_fit_intercept_changes_coefficients(data):
    X, y = data
    with_intercept = ridge.RidgeClassifier(num_classes=3, fit_intercept=True).fit(X, y)
    without_intercept = ridge.RidgeClassifier(num_classes=3, fit_intercept=False).fit(
        X, y
    )
    assert not np.allclose(with_intercept.model_.coef_, without_intercept.model_.coef_)


def test_set_params_after_construction_reaches_the_model(data):
    X, y = data
    model = ridge.RidgeClassifier(num_classes=3).set_params(fit_intercept=False)
    model.fit(X, y)
    assert model.model_.fit_intercept is False


def test_fit_does_not_depend_on_max_iter(data):
    X, y = data
    small = ridge.RidgeClassifier(num_classes=3, max_iter=1).fit(X, y)
    large = ridge.RidgeClassifier(num_classes=3, max_iter=50).fit(X, y)
    np.testing.assert_array_equal(small.model_.coef_, large.model_.coef_)


def test_baseline_grid_names_only_ridge_parameters():
    grid = baseline_ridge_param_grid()
    assert set(grid) <= set(RidgeClassifierCV().get_params())


def test_baseline_grid_search_runs(data):
    X, y = data
    search = GridSearchCV(
        RidgeClassifierCV(alphas=np.logspace(-3, 3, 7), class_weight="balanced"),
        param_grid=baseline_ridge_param_grid(),
        cv=StratifiedKFold(n_splits=3),
        error_score="raise",
    ).fit(X, y)
    assert set(search.best_params_) == set(baseline_ridge_param_grid())


def test_grid_search_over_wrapper_varies_fit_intercept(data):
    X, y = data
    search = GridSearchCV(
        ridge.RidgeClassifier(num_classes=3, class_weight="balanced"),
        param_grid={"fit_intercept": [True, False]},
        cv=StratifiedKFold(n_splits=3),
        error_score="raise",
    ).fit(X, y)
    scores = search.cv_results_["mean_test_score"]
    assert scores[0] != scores[1]
    assert (
        clone(search.best_estimator_).fit_intercept
        == search.best_params_["fit_intercept"]
    )
