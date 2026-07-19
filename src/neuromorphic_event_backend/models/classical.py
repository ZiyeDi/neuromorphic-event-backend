"""Matched-complexity classical model factory."""

from __future__ import annotations

from typing import Any

from sklearn.covariance import EllipticEnvelope
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, OneClassSVM


def build_classical_model(name: str, config: dict[str, Any], random_seed: int) -> Any:
    """Build a configured classifier without representation-specific privileges."""
    options = dict(config.get("models", {}).get(name, {}))
    if name == "logistic_regression":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", LogisticRegression(random_state=random_seed, **options)),
            ]
        )
    if name == "linear_svm":
        return Pipeline(
            [("scale", StandardScaler()), ("model", LinearSVC(random_state=random_seed, **options))]
        )
    if name == "random_forest":
        return RandomForestClassifier(random_state=random_seed, n_jobs=-1, **options)
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(random_state=random_seed, **options)
    if name == "mlp":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", MLPClassifier(random_state=random_seed, early_stopping=True, **options)),
            ]
        )
    if name == "isolation_forest":
        return IsolationForest(random_state=random_seed, n_jobs=-1, **options)
    if name == "one_class_svm":
        return Pipeline([("scale", StandardScaler()), ("model", OneClassSVM(**options))])
    if name == "robust_covariance":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", EllipticEnvelope(random_state=random_seed, **options)),
            ]
        )
    raise ValueError(f"Unknown classical model: {name}")


def model_score(model: Any, features: Any, unsupervised: bool = False) -> Any:
    """Return higher-is-more-anomalous continuous scores."""
    if unsupervised:
        if hasattr(model, "decision_function"):
            return -model.decision_function(features)
        return -model.score_samples(features)
    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(features)
    return model.predict(features)


def parameter_count(model: Any, input_dimension: int) -> int | None:
    """Estimate trainable scalar parameters for common sklearn estimators."""
    estimator = model.named_steps.get("model", model) if hasattr(model, "named_steps") else model
    if hasattr(estimator, "coef_"):
        return int(estimator.coef_.size + getattr(estimator, "intercept_", []).size)
    if hasattr(estimator, "coefs_"):
        return int(
            sum(weight.size for weight in estimator.coefs_)
            + sum(bias.size for bias in estimator.intercepts_)
        )
    if hasattr(estimator, "estimators_"):
        return int(sum(tree.tree_.node_count * 4 for tree in estimator.estimators_))
    if estimator.__class__.__name__ == "HistGradientBoostingClassifier":
        return None
    return input_dimension if hasattr(estimator, "support_vectors_") else None
