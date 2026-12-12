import json
from pathlib import Path
import numpy as np
from grader_contracts.linear_models import ClassificationInput, RegressionInput
from linear_models import compare_classical_models, train_linear_regression, train_logistic_classifier


def test_linear_regression_convergence():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(100, 2)); y = 3 * X[:, 0] - 2 * X[:, 1] + 5
    Xt = rng.normal(size=(20, 2)); yt = 3 * Xt[:, 0] - 2 * Xt[:, 1] + 5
    result = train_linear_regression(RegressionInput(X, y, Xt, yt, 0.05, 500))
    assert len(result.loss_history) == 500
    assert result.loss_history[-1] < result.loss_history[0]
    assert np.allclose(result.weights, [3, -2], atol=1e-2)
    assert np.isclose(result.bias, 5, atol=1e-2)
    assert np.allclose(result.predictions, yt, atol=1e-1)


def test_logistic_and_baselines():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(120, 2)); y = (X[:, 0] + X[:, 1] > 0).astype(int)
    Xt = rng.normal(size=(30, 2)); yt = (Xt[:, 0] + Xt[:, 1] > 0).astype(int)
    data = ClassificationInput(X, y, Xt, yt, 0.1, 600)
    result = train_logistic_classifier(data)
    assert result.loss_history[-1] < result.loss_history[0]
    assert np.all((result.probabilities >= 0) & (result.probabilities <= 1))
    assert np.mean(result.predictions == yt) >= 0.9
    comparison = compare_classical_models(data)
    for metric in (comparison.logistic_regression, comparison.decision_tree, comparison.knn):
        assert 0 <= metric.roc_auc <= 1 and 0 <= metric.accuracy <= 1