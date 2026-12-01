"""Shared helpers for retaining optimizer warnings in model records."""

from __future__ import annotations

import warnings

from sklearn.exceptions import ConvergenceWarning


def fit_with_convergence_diagnostics(estimator, X, y):
    """Fit an estimator and return its convergence warnings without hiding them."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        estimator.fit(X, y)
    messages = [str(item.message) for item in caught if issubclass(item.category, ConvergenceWarning)]
    return estimator, {
        "convergence_warning_count": len(messages),
        "convergence_warning_messages": " | ".join(messages),
    }
