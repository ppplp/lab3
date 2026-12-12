from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from grader_contracts.linear_models import (
    BaselineComparisonResult, ClassificationInput, ClassificationMetrics,
    ClassificationResult, RegressionInput, RegressionResult,
)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z))


def _metrics(y_true, y_pred, y_prob) -> ClassificationMetrics:
    return ClassificationMetrics(
        roc_auc=float(roc_auc_score(y_true, y_prob)),
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
    )


def train_linear_regression(data: RegressionInput) -> RegressionResult:
    X = np.asarray(data.train_features, dtype=np.float64)
    y = np.asarray(data.train_target, dtype=np.float64).reshape(-1)
    X_test = np.asarray(data.test_features, dtype=np.float64)
    n, p = X.shape
    weights = np.zeros(p, dtype=np.float64)
    bias = 0.0
    history = []
    for _ in range(int(data.epochs)):
        error = X @ weights + bias - y
        history.append(float(np.mean(error ** 2)))
        weights -= float(data.learning_rate) * (2.0 / n) * (X.T @ error)
        bias -= float(data.learning_rate) * (2.0 / n) * float(np.sum(error))
    return RegressionResult(weights, float(bias), history, X_test @ weights + bias)


def train_logistic_classifier(data: ClassificationInput) -> ClassificationResult:
    X = np.asarray(data.train_features, dtype=np.float64)
    y = np.asarray(data.train_target, dtype=np.float64).reshape(-1)
    X_test = np.asarray(data.test_features, dtype=np.float64)
    n, p = X.shape
    weights = np.zeros(p, dtype=np.float64)
    bias = 0.0
    history = []
    eps = 1e-15
    for _ in range(int(data.epochs)):
        prob = _sigmoid(X @ weights + bias)
        clipped = np.clip(prob, eps, 1.0 - eps)
        history.append(float(-np.mean(y * np.log(clipped) + (1-y) * np.log(1-clipped))))
        error = prob - y
        weights -= float(data.learning_rate) * (X.T @ error) / n
        bias -= float(data.learning_rate) * float(np.sum(error)) / n
    probabilities = _sigmoid(X_test @ weights + bias)
    predictions = (probabilities >= 0.5).astype(int)
    return ClassificationResult(weights, float(bias), history, probabilities, predictions)


def compare_classical_models(data: ClassificationInput) -> BaselineComparisonResult:
    X = np.asarray(data.train_features, dtype=np.float64)
    y = np.asarray(data.train_target, dtype=np.int64).reshape(-1)
    Xt = np.asarray(data.test_features, dtype=np.float64)
    yt = np.asarray(data.test_target, dtype=np.int64).reshape(-1)
    models = [
        LogisticRegression(max_iter=1000, random_state=42),
        DecisionTreeClassifier(random_state=42),
        KNeighborsClassifier(n_neighbors=5),
    ]
    results = []
    for model in models:
        model.fit(X, y)
        results.append(_metrics(yt, model.predict(Xt), model.predict_proba(Xt)[:, 1]))
    return BaselineComparisonResult(*results)
