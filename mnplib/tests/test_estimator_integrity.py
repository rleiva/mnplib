"""Fit lifecycle, input layout and ownership of evaluation data."""

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression
from sklearn.utils.validation import check_is_fitted

from mnplib import Nescience, NescienceClassifier, NescienceRegressor, Surfeit
from mnplib.timeseries import TimeSeries


@pytest.fixture(params=[(NescienceClassifier, "decision_tree"),
                        (NescienceRegressor, "linear_regression")])
def fitted(request):
    cls, family = request.param
    y = np.tile([0, 1], 100)
    X = pd.DataFrame({"a": y, "b": 1 - y})
    estimator = cls(models=[family], max_feature_prefixes=1, random_state=42).fit(X, y)
    return estimator, X, y


def test_full_input_schema_is_required_even_for_one_feature(fitted):
    estimator, X, y = fitted
    assert len(estimator.model_.selected_features) == 1
    for model in (estimator, estimator.model_, estimator.get_model(as_pipeline=True)):
        np.testing.assert_array_equal(model.predict(X), estimator.predict(X))
        invalid_inputs = [X[["b", "a"]], X[["a"]], X.assign(c=0), X.rename(columns={"b": "c"})]
        if model is estimator or model is estimator.model_:
            invalid_inputs.extend([X[["a"]].to_numpy(), X.assign(c=0).to_numpy()])
        for invalid in invalid_inputs:
            with pytest.raises(ValueError):
                model.predict(invalid)
            with pytest.raises(ValueError):
                model.score(invalid, y)
            if isinstance(estimator, NescienceClassifier):
                with pytest.raises(ValueError):
                    model.predict_proba(invalid)


def test_failed_refit_invalidates_model_and_reports(fitted):
    model, X, y = fitted
    with pytest.raises(ValueError):
        model.fit(X * 0, y)
    assert not hasattr(model, "best_artifacts_")
    for operation in (lambda: check_is_fitted(model), lambda: model.predict(X),
                      model.get_model, model.analysis, model.nescience, model.results_dataframe):
        with pytest.raises(NotFittedError):
            operation()
    model.fit(X, y)
    assert model.score(X, y) == pytest.approx(1)


def test_automl_training_data_are_independent(fitted):
    model, X, y = fitted
    expected_X, expected_y = X.to_numpy().copy(), y.copy()
    X.iloc[:, :] = 0
    y[:] = 0
    np.testing.assert_array_equal(model.X_, expected_X)
    np.testing.assert_array_equal(model.y_, expected_y)


@pytest.mark.parametrize("frame", [False, True])
def test_model_analysis_uses_training_snapshot(frame):
    X = np.arange(100.).reshape(-1, 1)
    if frame:
        X = pd.DataFrame(X, columns=["signal"])
    y = np.arange(100.)
    model = LinearRegression().fit(X, y)
    metric = Nescience(y_type="numeric").fit(X, y)
    expected = metric.nescience_model(model)
    if frame:
        X.iloc[:, :] = 0
    else:
        X[:] = 0
    y[:] = 0
    assert metric.nescience_model(model) == expected
    np.testing.assert_array_equal(metric.y_, np.arange(100.))


def test_time_series_owns_history_and_checks_future_columns():
    y = np.arange(80.)
    X = pd.DataFrame({"a": y, "b": -y})
    ts = TimeSeries(window_size=1, models=["moving_average"]).fit(y, X)
    y[-1] = 12345
    X.iloc[-1, :] = 0
    assert ts.forecast(1)[0] == 79
    assert ts.y_supervised_[-1] == 79
    np.testing.assert_array_equal(ts.X_exogenous_[-1], [79, -79])
    with pytest.raises(ValueError, match="order"):
        ts.forecast(2, X_future=X[["b", "a"]].iloc[:2])
    with pytest.raises(ValueError):
        ts.fit([0., 1.])
    with pytest.raises(NotFittedError):
        ts.forecast()
    with pytest.raises(NotFittedError):
        ts.analysis()


def test_failed_target_refit_invalidates_surfeit():
    metric = Surfeit().fit_y(np.arange(20.))
    with pytest.raises(ValueError):
        metric.fit_y([])
    with pytest.raises(NotFittedError):
        metric.surfeit_string("x0")
