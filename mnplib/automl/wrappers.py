"""
Small fitted-estimator wrappers used by feature-prefix searchers.
"""

from __future__ import annotations

from copy import deepcopy
from functools import partial

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.utils.validation import validate_data

from ..utils import _check_feature_matrix, _resolve_feature_names


class SelectedFeaturesEstimator:
    """
    Fitted estimator facade that accepts the original full feature matrix.
    """

    def __init__(
        self,
        estimator,
        selected_features,
        *,
        n_features_in: int,
        feature_names=None,
        transformer=None,
    ):
        self.estimator = estimator
        self.selected_features = tuple(int(index) for index in selected_features)
        self.n_features_in_ = int(n_features_in)
        self.feature_names_in_ = np.fromiter(
            _resolve_feature_names(feature_names=feature_names, n_features=self.n_features_in_),
            dtype=object,
        )
        self.transformer = transformer

        if hasattr(estimator, "classes_"):
            self.classes_ = np.asarray(estimator.classes_)
        if hasattr(estimator, "n_outputs_"):
            self.n_outputs_ = estimator.n_outputs_

    def _select(self, X):
        X_checked = _check_feature_matrix(X, self.n_features_in_, self.feature_names_in_)
        X_selected = X_checked[:, self.selected_features]

        if self.transformer is not None:
            return self.transformer.transform(X_selected)

        return X_selected

    def predict(self, X):
        return self.estimator.predict(self._select(X))

    def predict_proba(self, X):
        if not hasattr(self.estimator, "predict_proba"):
            raise AttributeError(
                "The selected estimator does not implement predict_proba()."
            )
        return self.estimator.predict_proba(self._select(X))

    def decision_function(self, X):
        if not hasattr(self.estimator, "decision_function"):
            raise AttributeError(
                "The selected estimator does not implement decision_function()."
            )
        return self.estimator.decision_function(self._select(X))

    def score(self, X, y):
        if hasattr(self.estimator, "score"):
            return self.estimator.score(self._select(X), y)

        predictions = self.predict(X)
        if hasattr(self, "classes_"):
            return accuracy_score(y, predictions)
        return r2_score(y, predictions)


def export_sklearn_model(model, *, as_pipeline: bool = False, columns=None):
    """Copy a fitted candidate using only scikit-learn prediction components."""
    if not isinstance(as_pipeline, (bool, np.bool_)):
        raise ValueError("as_pipeline must be a boolean.")

    wrapped = isinstance(model, SelectedFeaturesEstimator)
    estimator = deepcopy(model.estimator if wrapped else model)
    if not as_pipeline:
        return estimator

    selected = model.selected_features if wrapped else range(model.n_features_in_)
    selector = ColumnTransformer(
        [("features", "passthrough", list(selected))],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    # Column selection needs only the input schema, not training observations.
    schema = np.zeros((1, model.n_features_in_))
    steps = []
    if columns is not None:
        # Validate before selection without coercing unused text columns to numbers.
        frame = pd.DataFrame(schema, columns=columns)
        layout = FunctionTransformer().fit(frame)
        validate = partial(validate_data, layout, reset=False, dtype=None)
        validator = FunctionTransformer(validate).fit(frame)
        steps.append(("validate_features", validator))
    steps.append(("select_features", selector.fit(schema)))
    if wrapped and model.transformer is not None:
        steps.append(("preprocessing", deepcopy(model.transformer)))
    steps.append(("estimator", estimator))
    return Pipeline(steps)
