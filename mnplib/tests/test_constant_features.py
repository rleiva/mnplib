"""Constant attributes in empirical metrics, feature search, and forecasting."""

import numpy as np
import pandas as pd
import pytest

from mnplib import (
    Miscoding, Nescience, NescienceClassifier, NescienceRegressor,
    ResidualAnalysis, TimeSeriesAnalysis,
)
from mnplib.miscoding import feature_analysis, rank_features, select_features, subset_analysis
from mnplib.reporting import format_analysis


@pytest.fixture
def mixed_data():
    rng = np.random.default_rng(1)
    x = rng.normal(size=200)
    y = x + rng.normal(scale=0.15, size=len(x))
    X = pd.DataFrame({"offset": 1.0, "signal": x, "label": "fixed",
                      "group": np.where(x < 0, "left", "right")})
    return X, y


def test_constant_feature_diagnostics_and_refit(mixed_data):
    X, y = mixed_data
    metric = Miscoding().fit(X, y)
    table = metric.feature_analysis()
    pd.testing.assert_frame_equal(table, feature_analysis(X=X, y=y))
    assert "Constant" in format_analysis(table)
    assert table["miscoding"].is_monotonic_increasing
    assert set(table.loc[table.is_constant, "feature_name"]) == {"offset", "label"}
    for name in ("offset", "label"):
        assert metric.deficiency_feature(name) == 1
        assert metric.surplus_feature(name) == 0
        assert metric.miscoding_feature(name) == pytest.approx(1 / np.sqrt(2))
    assert metric.pairwise_miscoding_matrix().loc["offset", "label"] == 0

    X.loc[0, "offset"] += 1e-10
    assert metric.constant_features_.tolist() == [True, False, True, False]
    metric.fit(X, y)
    assert metric.constant_features_.tolist() == [False, False, True, False]
    assert 0 in metric.rank_features(return_details=True)["feature_order"]


@pytest.mark.parametrize("target", ["numeric", "categorical", "sparse", "constant"])
@pytest.mark.parametrize("subset", [[], [1], [3], [3, 1]])
def test_constants_preserve_empirical_context_and_requested_coordinates(mixed_data, target, subset):
    X, y = mixed_data
    if target == "categorical":
        y = np.where(y < 0, "a", "b")
    elif target == "sparse":
        y = np.arange(len(y)).astype(str)
    elif target == "constant":
        y = np.ones(len(y))
    metric = Miscoding(debug=True).fit(X, y)
    expected = metric.subset_analysis(subset)
    cached = set(metric._empirical_cache_)
    requested = [0, *subset, 2]
    actual = metric.subset_analysis(requested)
    assert set(metric._empirical_cache_) == cached
    assert actual["selected_features"] == requested
    assert actual["selected_feature_names"] == X.columns[requested].tolist()
    assert actual["n_selected_features"] == len(requested)
    np.testing.assert_array_equal(actual["mask"], np.isin(np.arange(X.shape[1]), requested))
    functional = subset_analysis(actual["mask"], X=X, y=y, debug=True)
    for key in expected.keys() - {"mask", "n_selected_features", "selected_features", "selected_feature_names"}:
        assert functional[key] == actual[key] == expected[key]
    if target == "sparse" and subset:
        assert not actual["is_reliable"]


def test_constant_cannot_improve_numeric_subset_by_changing_bins(mixed_data):
    X, y = mixed_data
    X = X[["signal", "offset"]]
    metric = Miscoding(y_type="numeric").fit(X, y)
    signal = metric.subset_analysis([0])
    combined = metric.subset_analysis([0, 1])
    assert combined["resolved_n_bins"] == signal["resolved_n_bins"] == 11
    assert combined["miscoding"] == signal["miscoding"]
    assert metric.select_features().tolist() == [True, False]
    assert metric.rank_features() == [0]
    assert metric._candidate_extensions([0], signal).empty

    coordinator = Nescience(y_type="numeric").fit(X, y)
    inputs = {"predictions": X["signal"].to_numpy(), "model_string": "x0"}
    assert coordinator.nescience(subset=[0], **inputs) == coordinator.nescience(subset=[0, 1], **inputs)


@pytest.mark.parametrize("criterion", ["deficiency", "miscoding"])
def test_search_skips_constants_without_renumbering_features(mixed_data, criterion):
    X, y = mixed_data
    ranked = rank_features(X=X, y=y, criterion=criterion, return_details=True)
    selected = select_features(X=X, y=y, return_details=True)
    assert set(ranked["feature_order"]) == {1, 3}
    assert selected["mask"].tolist() == [False, True, False, False]
    for details in (ranked, selected):
        assert set(details["path"]["feature_index"]) <= {1, 3}
        assert details["features"]["is_constant"].sum() == 2
        assert list(details["pairwise_miscoding"].columns) == list(X.columns)


@pytest.mark.parametrize("constant_target", [False, True])
def test_only_constants_produce_empty_searches(constant_target):
    X = np.ones((100, 3))
    y = np.ones(100) if constant_target else np.arange(100)
    metric = Miscoding().fit(X, y)
    assert metric.feature_analysis()["is_constant"].all()
    assert not metric.select_features().any()
    assert metric.rank_features() == []
    assert metric.select_features(return_details=True)["path"].empty
    assert metric.rank_features(return_details=True)["path"].empty
    assert metric.subset_analysis([1, 2])["resolved_n_bins"] is None
    assert metric.miscoding_subset([0, 1, 2]) == metric.miscoding_subset([])
    np.testing.assert_allclose(metric.miscoding_feature(), 0 if constant_target else 1 / np.sqrt(2))
    with pytest.raises(ValueError, match="duplicate"):
        metric.subset_analysis([0, 0])


@pytest.mark.parametrize("estimator", [NescienceClassifier, NescienceRegressor])
def test_tabular_search_requires_a_varying_feature(estimator):
    with pytest.raises(ValueError, match="nonconstant feature"):
        estimator().fit(np.ones((100, 2)), np.arange(100) % 2)


@pytest.mark.parametrize("estimator,family", [
    (NescienceClassifier, "linear_svc"),
    (NescienceRegressor, "linear_regression"),
])
def test_constant_text_column_preserves_numeric_inference(estimator, family):
    x = np.linspace(0, 1, num=200)
    X = pd.DataFrame({"signal": x})
    y = (x > 0.5).astype(int) if estimator is NescienceClassifier else x
    options = dict(X_type="auto", models=[family], random_state=1)
    reference = estimator(**options).fit(X, y)
    augmented = estimator(**options).fit(X.assign(tag="fixed"), y)
    metric = augmented.nescience_.miscoding_
    assert metric.X_isnumeric_ == [True, False]
    assert metric.constant_features_.tolist() == [False, True]
    assert augmented.components() == pytest.approx(reference.components())
    assert augmented.best_result_.is_reliable == reference.best_result_.is_reliable
    inputs = X.assign(tag="fixed")
    np.testing.assert_array_equal(
        augmented.get_model(as_pipeline=True).predict(inputs), augmented.predict(inputs),
    )


@pytest.mark.parametrize("estimator,family", [
    (NescienceClassifier, "linear_svc"),
    (NescienceClassifier, "logistic_regression"),
    (NescienceClassifier, "naive_bayes"),
    (NescienceClassifier, "decision_tree"),
    (NescienceClassifier, "mlp"),
    (NescienceClassifier, "polynomial_svc"),
    (NescienceRegressor, "linear_regression"),
    (NescienceRegressor, "linear_svr"),
    (NescienceRegressor, "decision_tree"),
    (NescienceRegressor, "mlp"),
    (NescienceRegressor, "polynomial_svr"),
])
def test_automl_candidates_and_exports_ignore_constants(estimator, family):
    signal = np.tile([-1., 1.], 60)
    X = pd.DataFrame({"bias": 3., "signal": signal, "padding": 0.})
    y = (signal > 0).astype(int) if estimator is NescienceClassifier else signal
    model = estimator(
        models=[family], random_state=1,
        search_options={"mlp": {"max_candidates": 1, "solver": "lbfgs", "max_iter": 1000}},
    ).fit(X, y)
    for result in model.results_:
        assert result.artifacts.description.feature_indices == (1,)
        assert set(result.artifacts.subset) <= {1}
    assert model.get_model().n_features_in_ == 1
    changed = X.assign(bias=signal * 100, padding=signal * -20)
    np.testing.assert_allclose(model.predict(changed), model.predict(X))
    np.testing.assert_allclose(model.get_model(as_pipeline=True).predict(changed), model.predict(X))


def test_constant_exogenous_lags_are_reported_but_not_ranked():
    signal = np.random.default_rng(3).integers(0, 2, 200)
    X = pd.DataFrame({"fixed": 7, "signal": signal})
    analysis = TimeSeriesAnalysis(max_lag=2).fit(np.roll(signal, 1), X)
    rows = analysis.lag_analysis()
    assert rows.loc[rows.is_constant, "feature_name"].tolist() == ["fixed_lag_1", "fixed_lag_2"]
    assert analysis.select_lags() == ["signal_lag_1"]
    assert set(analysis.rank_lags()) == {"signal_lag_1", "signal_lag_2", "y_lag_1", "y_lag_2"}
    assert analysis.subset_analysis(["fixed_lag_1"])["resolved_n_bins"] is None


def test_residual_explanations_detect_constants_within_anomalies():
    y = np.tile([0, 1], 100)
    X = pd.DataFrame({"signal": y, "group": np.repeat([0, 1], 100)})
    predictions = y.copy()
    predictions[:100] = 1 - y[:100]
    report = ResidualAnalysis().fit(X, y, predictions=predictions).feature_analysis()
    table = report["feature_analysis"].set_index("feature_name")
    assert table.loc["group", "is_constant"]
    assert report["selected_feature_names"] == ["signal"]
    empty = ResidualAnalysis().fit(X, y, predictions=y).feature_analysis()
    assert list(empty["feature_analysis"].columns) == list(report["feature_analysis"].columns)
