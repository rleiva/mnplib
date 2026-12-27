"""Executable descriptions of lag rules and sequential forecasting filters."""

import numpy as np
from sklearn.utils.validation import check_is_fitted
from ..artifacts import ModelArtifacts, _fitted_subset
from ..description import ModelDescription
from ..language import Binary, Constant, Feature, Recurrence, Vector
from ...utils import _resolve_feature_names
from .base import resolve_feature_indices
from .linear import linear_expression


def fixed_model_description(model, *, feature_names=None, feature_indices=None):
    """Describe a fitted finite-window forecaster in original lag coordinates."""
    check_is_fitted(model)
    indices = resolve_feature_indices(feature_indices, n_features=int(model.n_features_in_))
    names = _resolve_feature_names(feature_names=feature_names, n_features=len(indices))
    features = tuple(Feature(index, str(name)) for index, name in zip(indices, names))
    weights = np.asarray(model.weights_, dtype=float)
    subset = [index for index, weight in zip(indices, weights) if weight != 0]
    return ModelDescription(
        type(model).__name__, linear_expression(weights, model.intercept_, features),
        tuple(indices), tuple(str(name) for name in names),
        {"features_used": subset, "n_terms": int(np.count_nonzero(weights))},
    )


def _filter_expression(model, features):
    """Describe a time-invariant, zero-initialized univariate filter."""
    def vector(values):
        return Vector(tuple(Constant(float(x)) for x in values))

    def matrix(values):
        return Vector(tuple(vector(row) for row in values))

    state = model.result_.filter_results
    covariance = state.initial_state_cov
    selection = state.selection[:, :, 0]
    observation_variance = None
    if model.family == "arima":
        # A common covariance scale cancels from the gain. Preserve the diffuse
        # initialization relative to the fitted innovation variance.
        variance = state.state_cov[0, 0, 0]
        if not np.isfinite(variance) or variance <= 0:
            raise ValueError("ARIMA requires a positive innovation variance.")
        covariance = covariance / variance
        shock = vector(selection[:, 0])
    else:
        # Each independent disturbance contributes one row of loadings.
        variances = np.diag(state.state_cov[:, :, 0])
        loadings = (selection * np.sqrt(variances)).T
        shock = vector(loadings[0]) if len(loadings) == 1 else matrix(loadings)
        observation_variance = Constant(float(state.obs_cov[0, 0, 0]))

    return Recurrence(
        Vector(features), Constant(model.offset_), vector(state.design[0, :, 0]),
        matrix(state.transition[:, :, 0]), shock, matrix(covariance), observation_variance,
    )


def statsmodels_description(model, *, feature_names=None, feature_indices=None):
    """Encode the finite lag polynomial or the fitted innovations recurrence."""
    count = model.n_features_in_
    indices = resolve_feature_indices(feature_indices, n_features=count)
    if feature_names is None:
        feature_names = model.feature_names_in_
    names = _resolve_feature_names(feature_names=feature_names, n_features=count)
    features = tuple(Feature(index, str(name)) for index, name in zip(indices, names))
    if model.uses_recurrence:
        expression = _filter_expression(model, features)
    elif model.order[1]:
        # Integrated lag weights sum to one. Keep the level exact when rounding
        # the fitted coefficients by applying them only to differences.
        first, *others = np.flatnonzero(model.weights_)
        level = features[first]
        differences = [Binary("-", level, features[i]) for i in others]
        change = linear_expression(-model.weights_[others], 0, differences)
        expression = Binary("+", level, change)
    else:
        expression = linear_expression(model.weights_, model.intercept_, features)
    return ModelDescription(type(model.result_.model).__name__, expression,
                            tuple(indices), tuple(map(str, names)))


def time_series_model_artifacts(model, X, *, feature_names=None, feature_indices=None):
    """Use the shared canonical description for lag-based evaluation artifacts."""
    from ..description import describe_model
    description = describe_model(model, feature_names=feature_names, feature_indices=feature_indices)
    return ModelArtifacts(_fitted_subset(model, description.feature_indices),
                          np.asarray(model.predict(X)), description)
