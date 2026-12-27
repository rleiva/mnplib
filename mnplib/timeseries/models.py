"""
Forecasting models and canonical time-series descriptions.

Model descriptions are explicit strings consumed by the surfeit component of
nescience. They should be stable, readable, and semantically richer than the
ordinary Python ``repr`` of a fitted estimator.
"""

from __future__ import annotations

from math import comb
import numpy as np

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils import check_array
from sklearn.utils.validation import check_is_fitted


class FixedLinearForecaster(BaseEstimator, RegressorMixin):
    """Linear forecaster with fixed user-supplied coefficients.

    This estimator is used for moving-average and exponential-smoothing
    candidates. It behaves like a scikit-learn regressor but does not learn
    coefficients from data. Empty weights specify an intercept-only forecast.
    """

    def __init__(self, weights, intercept: float = 0.0, name: str = "fixed_linear"):
        self.weights = weights
        self.intercept = intercept
        self.name = name

    def fit(self, X, y=None):
        X = check_array(X, dtype=float, ensure_min_features=0)
        weights = np.asarray(self.weights, dtype=float)
        if weights.ndim != 1:
            raise ValueError("weights must be one-dimensional.")
        if X.shape[1] != weights.shape[0]:
            raise ValueError(
                f"weights length {weights.shape[0]} does not match X with {X.shape[1]} columns."
            )
        self.weights_ = weights
        self.intercept_ = float(self.intercept)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        check_is_fitted(self)
        return check_array(X, dtype=float, ensure_min_features=0) @ self.weights_ + self.intercept_

    def score(self, X, y):
        check_is_fitted(self)
        y = np.asarray(y, dtype=float).ravel()
        prediction = self.predict(X)
        denominator = float(np.sum((y - np.mean(y)) ** 2))
        if denominator == 0.0:
            return 0.0
        numerator = float(np.sum((y - prediction) ** 2))
        return 1.0 - numerator / denominator

    def __repr__(self):
        weights = np.array2string(np.asarray(self.weights), precision=6)
        return f"FixedLinearForecaster(name={self.name!r}, weights={weights})"


class StatsmodelsForecastModel:
    """Univariate ARIMA or structural forecaster with native predictions."""

    def __init__(self, result, *, name: str, constant_lags):
        from statsmodels.tsa.statespace.structural import UnobservedComponents

        self.result_ = result
        self.name = str(name)
        self.family = "state_space" if isinstance(result.model, UnobservedComponents) else "arima"
        self.order = tuple(result.model.order) if self.family == "arima" else None
        self.uses_recurrence = self.order is None or self.order[2] > 0
        self.n_features_in_ = len(constant_lags) if self.uses_recurrence else sum(self.order[:2])
        self.feature_names_in_ = np.asarray(
            [f"y_lag_{i + 1}" for i in range(self.n_features_in_)], dtype=object
        )
        self.offset_ = float(result.filter_results.obs_intercept[0, 0])
        if self.uses_recurrence:
            self.selected_feature_indices_ = np.flatnonzero(~np.asarray(constant_lags, dtype=bool))
        else:
            # Expand (1 - phi(B)) (1 - B)^d in the original target coordinates.
            d = self.order[1]
            difference = [(-1)**i * comb(d, i) for i in range(d + 1)]
            self.weights_ = -np.convolve(np.r_[1., -result.arparams], difference)[1:]
            self.intercept_ = self.offset_ * (1 - np.sum(result.arparams))
            self.selected_feature_indices_ = np.flatnonzero(self.weights_)

    def predict(self, X):
        """Predict from lag rows, reinitializing the filter on each input series."""
        X = check_array(X, dtype=float, ensure_min_features=0)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} target lags.")
        if not self.uses_recurrence:
            return X @ self.weights_ + self.intercept_
        if not np.array_equal(X[1:, 1:], X[:-1, :-1]):
            raise ValueError("Filtering requires consecutive, overlapping lag windows.")
        history = np.concatenate((X[0, :0:-1], X[:, 0]))
        filtered = self.result_.apply(history, refit=False)
        return np.asarray(filtered.predict(start=self.n_features_in_, end=len(history)))

    def score(self, X, y):
        y_array = np.asarray(y, dtype=float).ravel()
        prediction = self.predict(X)
        if prediction.shape[0] != y_array.shape[0]:
            raise ValueError("X and y have inconsistent lengths.")
        denominator = float(np.sum((y_array - np.mean(y_array)) ** 2))
        if denominator == 0.0:
            return 0.0
        numerator = float(np.sum((y_array - prediction) ** 2))
        return 1.0 - numerator / denominator

    def forecast(self, steps: int = 1, X_future=None) -> np.ndarray:
        if X_future is not None:
            raise ValueError("This forecasting model does not use future exogenous values.")
        steps = int(steps)
        if steps < 1:
            raise ValueError("steps must be positive.")
        return np.asarray(self.result_.forecast(steps=steps), dtype=float).ravel()

    def __repr__(self):
        return f"StatsmodelsForecastModel(name={self.name!r}, family={self.family!r})"


def moving_average_weights(window: int) -> np.ndarray:
    """Return normalized moving-average weights for a lag window."""
    if int(window) < 1:
        raise ValueError("window must be positive.")
    return np.repeat(1.0 / int(window), int(window))


def exponential_smoothing_weights(window: int, alpha: float) -> np.ndarray:
    """Return normalized finite-window exponential-smoothing weights."""
    window = int(window)
    alpha = float(alpha)
    if window < 1:
        raise ValueError("window must be positive.")
    if alpha <= 0.0 or alpha >= 1.0:
        raise ValueError("alpha must lie in the open interval (0, 1).")
    weights = alpha * (1.0 - alpha) ** np.arange(window)
    return weights / np.sum(weights)
