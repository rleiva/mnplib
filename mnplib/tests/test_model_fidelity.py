"""Canonical predictions must represent the estimator used for scoring."""

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier

from mnplib import Mismodel, Nescience, NescienceClassifier, NescienceRegressor, describe_model
from mnplib.models.language import execute
from mnplib.timeseries import TimeSeries


@pytest.mark.parametrize("classification", [False, True])
def test_drift_is_rejected_by_metrics_and_search(classification):
    z = np.arange(200.)
    X = (1000123 + z).reshape(-1, 1)
    if classification:
        y = z >= 100
        model = DecisionTreeClassifier(random_state=0)
        search = NescienceClassifier(models=["decision_tree"], random_state=0)
    else:
        y = 1.234567 * z
        model = LinearRegression()
        search = NescienceRegressor(models=["linear_regression"])
    model.fit(X, y)
    for metric in (Nescience(), Mismodel()):
        with pytest.raises(ValueError, match="fidelity"):
            metric.fit(X, y).model_analysis(model)
    if classification:
        search.fit(X, y)
        assert search.get_model().get_depth() == 0
        np.testing.assert_array_equal(execute(describe_model(search).ast, X), search.predict(X))
    else:
        with pytest.raises(ValueError, match="No candidate"):
            search.fit(X, y)
        assert not search.results_
    assert search.diagnostics_[0]["reason"] == "description_fidelity_failed"
    assert search.diagnostics_[0]["n_mismatched_predictions"] > 0


def test_fidelity_uses_local_columns_for_explicit_feature_indices():
    X = np.tile([[1., 0., 0.], [0., 0., 1.], [0., 1., 0.]], (50, 1))
    y = X[:, 2] - X[:, 0]
    model = LinearRegression().fit(X[:, [2, 0]], y)
    metric = Nescience().fit(X, y)
    assert np.isfinite(metric.nescience_model(model, feature_indices=[2, 0]))


def test_failed_description_does_not_abort_prefix_search(monkeypatch):
    from mnplib.automl import evaluator

    describe = evaluator.sklearn_model_artifacts

    def describe_prefix(model, X, **kwargs):
        if X.shape[1] == 1:
            raise RecursionError("Cannot render candidate")
        return describe(model, X, **kwargs)

    monkeypatch.setattr(evaluator, "sklearn_model_artifacts", describe_prefix)
    X = np.tile([[0., 0.], [0., 1.], [1., 0.], [1., 1.]], (50, 1))
    search = NescienceRegressor(models=["linear_regression"]).fit(X, X.sum(axis=1))
    assert search.diagnostics_[0]["reason"] == "description_failed"
    assert search.best_candidate_name_ == "linear_regression_prefix_2"


@pytest.mark.parametrize("cls", [NescienceClassifier, NescienceRegressor])
def test_pruned_candidates_respect_minimum_leaf_size(cls):
    X = np.arange(8).reshape(-1, 1)
    search = cls(models=["decision_tree"], random_state=0).fit(X, np.arange(8) % 2)
    for result in search.results_:
        assert result.model.estimator.min_samples_leaf == 5
        assert result.model.estimator.get_depth() == 0


def test_lagged_forecasts_are_checked_before_selection(monkeypatch):
    monkeypatch.setattr("mnplib.models.artifacts.execute", lambda ast, X: np.zeros(len(X)))
    ts = TimeSeries(window_size=2, models=["moving_average", "autoregressive", "exponential_smoothing"])
    with pytest.raises(ValueError, match="description_fidelity_failed"):
        ts.fit(np.arange(80.))
    assert {d["family"] for d in ts.diagnostics_} == set(ts.models)


def test_deep_tree_description_preserves_decision_paths():
    X = (3 * np.arange(600) - 900).reshape(-1, 1)
    model = DecisionTreeClassifier(random_state=0).fit(X, np.arange(600) % 2)
    assert model.get_depth() == 599
    description = describe_model(model)
    np.testing.assert_array_equal(execute(description.canonical, X), model.predict(X))


def test_wide_linear_description_preserves_terms():
    X = np.tile([0., 1.], (600, 1)).T
    model = LinearRegression().fit(X, [0., 600.])
    description = describe_model(model)
    assert len(description.metadata["features_used"]) == 600
    np.testing.assert_allclose(execute(description.canonical, X), model.predict(X), atol=1e-10)
