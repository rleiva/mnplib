"""Standalone lag diagnostics and their forecasting integration."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression

from mnplib import TimeSeriesAnalysis
from mnplib.miscoding import Miscoding
from mnplib.timeseries import TimeSeries


RELIABILITY_FIELDS = {
    "is_reliable", "failure_reason", "n_samples", "resolved_n_bins",
    "n_observed_joint_states", "mean_joint_occupancy",
    "n_singleton_joint_states", "singleton_state_fraction", "singleton_sample_fraction",
}
SCORES = ["deficiency", "surplus", "miscoding"]


@pytest.fixture
def series():
    rng = np.random.default_rng(7)
    x = rng.integers(0, 2, size=600).astype(float)
    y = np.concatenate(([0.0, 0.0], x[:-2]))
    return y, pd.DataFrame({"signal": x})


def test_standalone_analysis_does_not_fit_forecasting_models(monkeypatch, series):
    def reject_model_fit(*args, **kwargs):
        pytest.fail("Lag analysis must not fit a forecasting model.")

    monkeypatch.setattr(TimeSeries, "_fit_searchers", reject_model_fit)
    monkeypatch.setattr(LinearRegression, "fit", reject_model_fit)
    y, X = series
    analysis = TimeSeriesAnalysis(max_lag=4).fit(y, X)
    assert analysis.lag_analysis().shape[0] == 8
    assert analysis.subset_analysis(["signal_lag_2"])["miscoding"] == 0.0
    assert analysis.select_lags() == ["signal_lag_2"]
    assert analysis.rank_lags(max_features=1) == ["signal_lag_2"]
    assert analysis.pairwise_miscoding_matrix().shape == (8, 8)
    assert not hasattr(analysis, "model_")
    assert not hasattr(analysis, "nescience_")


def test_shared_alignment_and_exogenous_names():
    y = np.arange(12.0)
    X = pd.DataFrame({"a": y + 100, "b": y + 200}, index=np.arange(12)[::-1])
    analysis = TimeSeriesAnalysis(max_lag=3).fit(y, X)
    np.testing.assert_array_equal(analysis.target_positions_, np.arange(3, 12))
    np.testing.assert_array_equal(analysis.y_supervised_, y[3:])
    np.testing.assert_array_equal(
        analysis.X_supervised_[0], [2, 1, 0, 102, 101, 100, 202, 201, 200]
    )
    table = analysis.lag_analysis()
    assert table["n_samples"].tolist() == [9] * 9
    assert table["feature_index"].tolist() == list(range(9))
    assert table["feature_name"].tolist() == list(analysis.feature_names_in_)
    assert table["lag"].tolist() == [1, 2, 3] * 3
    assert table["source"].tolist() == ["target"] * 3 + ["exogenous"] * 6
    assert table["attribute"].tolist() == ["y"] * 3 + ["a"] * 3 + ["b"] * 3
    assert RELIABILITY_FIELDS <= set(table)


def test_lag_and_subset_scores_equal_miscoding_on_aligned_data(series):
    y, X = series
    analysis = TimeSeriesAnalysis(max_lag=4).fit(y, X)
    direct = Miscoding(X_type="numeric", y_type="numeric").fit(
        pd.DataFrame(analysis.X_supervised_, columns=analysis.feature_names_in_),
        analysis.y_supervised_,
    )
    expected = direct.feature_analysis().sort_values("feature_index", ignore_index=True)
    actual = analysis.lag_analysis()
    pd.testing.assert_frame_equal(actual[expected.columns], expected)
    expected_subset = direct.subset_analysis([0, 5])
    actual_subset = analysis.subset_analysis(["y_lag_1", "signal_lag_2"])
    for key in SCORES + sorted(RELIABILITY_FIELDS):
        assert actual_subset[key] == expected_subset[key]
    assert actual_subset["selected_lags"] == [
        {"source": "target", "attribute": "y", "lag": 1,
         "feature_index": 0, "feature_name": "y_lag_1"},
        {"source": "exogenous", "attribute": "signal", "attribute_index": 0,
         "lag": 2, "feature_index": 5, "feature_name": "signal_lag_2"},
    ]


@pytest.mark.parametrize("subset", [
    ["y_lag_1", "signal_lag_2"], [0, 5],
    [True, False, False, False, False, True, False, False],
])
def test_subset_names_indices_and_mask(series, subset):
    y, X = series
    report = TimeSeriesAnalysis(max_lag=4).fit(y, X).subset_analysis(subset)
    assert report["selected_features"] == [0, 5]
    assert report["n_selected_features"] == 2
    assert report["is_reliable"]
    assert np.isfinite([report[key] for key in SCORES]).all()


@pytest.mark.parametrize("subset", [["missing"], ["y_lag_1", "y_lag_1"], [99], [True]])
def test_invalid_subset(series, subset):
    with pytest.raises(ValueError):
        TimeSeriesAnalysis(max_lag=4).fit(*series).subset_analysis(subset)


def test_empty_subset_and_zero_length_search_paths(series):
    analysis = TimeSeriesAnalysis(max_lag=3).fit(*series)
    report = analysis.subset_analysis([])
    assert report["selected_lags"] == []
    assert report["n_selected_features"] == 0
    assert report["is_reliable"]
    assert report["failure_reason"] is None
    assert report["surplus"] == 0.0
    for method in (analysis.select_lags, analysis.rank_lags):
        assert method(max_features=0) == []
        details = method(max_features=0, return_details=True)
        assert details["path"].empty
        assert {"source", "attribute", "lag", *RELIABILITY_FIELDS} <= set(details["path"])
    assert analysis.select_lags(min_improvement=1.0) == []


@pytest.mark.parametrize("criterion", ["miscoding", "deficiency"])
def test_selection_and_ranking_details_preserve_miscoding_semantics(series, criterion):
    analysis = TimeSeriesAnalysis(max_lag=4).fit(*series)
    selected = analysis.select_lags(max_features=3, return_details=True)
    ranked = analysis.rank_lags(max_features=3, criterion=criterion, return_details=True)
    expected_order = analysis.miscoding_.rank_features(max_features=3, criterion=criterion)
    assert ranked["feature_order"] == expected_order
    assert ranked["feature_names"] == analysis.rank_lags(max_features=3, criterion=criterion)
    assert len(set(ranked["feature_names"])) == 3
    assert selected["selected_feature_names"] == ["signal_lag_2"]
    assert selected["subset"]["selected_lags"][0]["lag"] == 2
    assert selected["subset"]["miscoding"] == 0.0
    assert selected["mask"].dtype == bool
    for details in (selected, ranked):
        assert {"source", "attribute", "lag", *RELIABILITY_FIELDS} <= set(details["path"])
        assert {"source", "attribute", "lag", *RELIABILITY_FIELDS} <= set(details["features"])
        assert details["path"]["is_reliable"].all()
        assert "pairwise_miscoding" not in details
    assert analysis.miscoding_._pairwise_miscoding_matrix_ is None


def test_pairwise_matrix_is_named_symmetric_and_independent(series):
    analysis = TimeSeriesAnalysis(max_lag=3).fit(*series)
    matrix = analysis.pairwise_miscoding_matrix()
    assert list(matrix.index) == list(matrix.columns) == list(analysis.feature_names_in_)
    np.testing.assert_allclose(matrix, matrix.T)
    np.testing.assert_allclose(np.diag(matrix), 0.0)
    matrix.iloc[0, 0] = 42.0
    assert analysis.pairwise_miscoding_matrix().iloc[0, 0] == 0.0


def test_sparse_estimates_expose_diagnostics_without_suppressing_values():
    y = np.random.default_rng(1).normal(size=30)
    analysis = TimeSeriesAnalysis(max_lag=20).fit(y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        subset = analysis.subset_analysis(list(range(20)))
        ranked = analysis.rank_lags(return_details=True)
        selected = analysis.select_lags(return_details=True)
    assert not subset["is_reliable"]
    assert subset["failure_reason"] == "joint_distribution_too_sparse"
    assert np.isfinite([subset[key] for key in SCORES]).all()
    assert subset["n_samples"] == 10
    assert len(ranked["path"]) == 20
    assert not ranked["path"]["is_reliable"].all()
    assert np.isfinite(ranked["path"][SCORES]).all().all()
    assert RELIABILITY_FIELDS <= set(selected["subset"])
    with pytest.warns(RuntimeWarning, match="sparsely populated") as caught:
        assert analysis.rank_lags() == ranked["feature_names"]
    assert len(caught) == 1


def test_constant_series_and_refitting_reset_analysis_state(series):
    analysis = TimeSeriesAnalysis(max_lag=3).fit(*series)
    analysis.pairwise_miscoding_matrix()
    analysis.fit(np.ones(40))
    assert list(analysis.feature_names_in_) == ["y_lag_1", "y_lag_2", "y_lag_3"]
    assert analysis.X_exogenous_ is None
    assert analysis.miscoding_._pairwise_miscoding_matrix_ is None
    np.testing.assert_array_equal(analysis.lag_analysis()[SCORES], 0.0)
    assert analysis.select_lags() == []
    with pytest.raises(ValueError):
        analysis.fit([1, 2])
    with pytest.raises(NotFittedError):
        analysis.lag_analysis()


def test_input_mutation_does_not_change_fitted_analysis(series):
    y, X = series
    analysis = TimeSeriesAnalysis(max_lag=3).fit(y, X)
    expected = analysis.lag_analysis()
    y[:] = -10
    X.iloc[:, :] = -10
    pd.testing.assert_frame_equal(analysis.lag_analysis(), expected)
    assert (analysis.y_supervised_ >= 0).all()
    assert (analysis.X_exogenous_ >= 0).all()


@pytest.mark.parametrize("method,args", [
    ("lag_analysis", ()), ("subset_analysis", ([],)),
    ("select_lags", ()), ("rank_lags", ()), ("pairwise_miscoding_matrix", ()),
])
def test_analysis_requires_fit(method, args):
    with pytest.raises(NotFittedError):
        getattr(TimeSeriesAnalysis(), method)(*args)


@pytest.mark.parametrize("max_lag", [0, -1, True, 1.5, "bad", None, 20, 21])
def test_invalid_max_lag(max_lag):
    with pytest.raises(ValueError):
        TimeSeriesAnalysis(max_lag=max_lag).fit(np.arange(20.0))


def test_auto_max_lag_and_clone():
    analysis = TimeSeriesAnalysis().fit(np.arange(100.0))
    assert analysis.max_lag_ == 10
    assert analysis.lag_analysis()["n_samples"].eq(90).all()
    copied = clone(analysis)
    assert copied.get_params() == analysis.get_params()
    assert not copied.__sklearn_is_fitted__()


@pytest.mark.parametrize("y,X", [
    ([1, 2], None), ([1, np.nan, 2], None), ([1, np.inf, 2], None),
    ([[1, 2], [3, 4], [5, 6]], None),
    (np.arange(10.0), np.ones((9, 1))),
    (np.arange(10.0), pd.DataFrame({"a": [np.inf] * 10})),
    (np.arange(10.0), pd.DataFrame({"a": [np.nan] * 10})),
    (np.arange(10.0), pd.DataFrame({"a": ["text"] * 10})),
    (np.arange(10.0), pd.DataFrame(np.ones((10, 2)), columns=["a", "a"])),
    (np.arange(10.0), pd.DataFrame({"y": np.ones(10)})),
])
def test_invalid_input_data(y, X):
    with pytest.raises(ValueError):
        TimeSeriesAnalysis(max_lag=2).fit(y, X)


def test_array_exogenous_names(series):
    y, X = series
    analysis = TimeSeriesAnalysis(max_lag=2).fit(y, X.to_numpy())
    assert list(analysis.feature_names_in_) == ["y_lag_1", "y_lag_2", "x0_lag_1", "x0_lag_2"]


def test_invalid_encoding_and_search_options(series):
    with pytest.raises(ValueError, match="X_type"):
        TimeSeriesAnalysis(X_type="invalid").fit(*series)
    analysis = TimeSeriesAnalysis(max_lag=2).fit(*series)
    with pytest.raises(ValueError, match="criterion"):
        analysis.rank_lags(criterion="invalid")
    with pytest.raises(ValueError, match="max_features"):
        analysis.select_lags(max_features=-1)
    with pytest.raises(ValueError, match="min_improvement"):
        analysis.select_lags(min_improvement=-1)


@pytest.mark.parametrize("exogenous", [False, True])
@pytest.mark.parametrize("max_lag", [None, 2])
def test_forecasting_delegates_without_changing_selected_model(series, exogenous, max_lag):
    y, X = series
    X = X if exogenous else None
    model = TimeSeries(window_size=3, models=["moving_average"]).fit(y, X)
    best = model.best_result_
    forecast = model.forecast(3)
    expected = TimeSeriesAnalysis(max_lag=3 if max_lag is None else max_lag).fit(y, X)
    pd.testing.assert_frame_equal(model.lag_analysis(max_lag=max_lag), expected.lag_analysis())
    assert model.best_result_ is best
    np.testing.assert_array_equal(model.forecast(3), forecast)
