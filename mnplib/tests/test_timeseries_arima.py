"""ARIMA search, sequential descriptions and native forecast alignment."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from statsmodels.tsa.arima.model import ARIMA

from mnplib import Surfeit, TimeSeries, describe_model
from mnplib.models import ModelDescription
from mnplib.models.language import Recurrence, execute, parse, render
from mnplib.timeseries import searchers
from mnplib.timeseries.lagged import LaggedRepresentationBuilder


def series():
    noise = np.random.default_rng(42).normal(size=201)
    return np.cumsum(noise[1:] + 0.6 * noise[:-1])


def arima(*orders, window=3, **options):
    return TimeSeries(window_size=window, models=["arima"],
                      search_options={"arima": {"orders": orders, **options}})


def test_search_is_opt_in_and_covers_the_bounded_grid():
    y = series()
    defaults = TimeSeries(window_size=3).fit(y)
    assert "arima" not in set(defaults.results_dataframe()["family"])
    ts = TimeSeries(window_size=3, models=["arima", "moving_average"]).fit(y)
    table = ts.results_dataframe()
    expected = {(p, d, q) for p in range(3) for d in (0, 1) for q in range(3) if p + q <= 2}
    evaluated = {row["order"] for row in table.loc[table.family == "arima", "hyperparameters"]}
    skipped = {item["order"] for item in ts.diagnostics_ if item["family"] == "arima"}
    assert evaluated | skipped == expected
    assert not evaluated & skipped
    assert {(0, 1, 0), (0, 1, 1)} <= evaluated
    assert table["nescience"].is_monotonic_increasing
    assert table.iloc[0]["candidate"] == ts.model_name_
    assert np.isfinite(table["nescience"]).all()


@pytest.mark.parametrize("order", [(0, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (0, 0, 3),
                                  (0, 1, 1), (1, 1, 1), (0, 1, 2)])
def test_native_forecasts_and_executable_artifacts(order):
    p, d, q = order
    window = 3 if d else 1
    y = series() if d else np.diff(series())
    ts = arima(order, order, window=window).fit(y)
    assert len(ts.candidate_results_) == 1
    reference = ARIMA(y, order=order).fit()
    expected = reference.get_prediction(start=window, end=len(y) - 1).predicted_mean
    np.testing.assert_allclose(ts.fitted_values()[window:], expected)
    np.testing.assert_allclose(ts.forecast(7), reference.forecast(7))
    np.testing.assert_allclose(ts.forecast(1), reference.forecast(1))
    result = ts.best_result_
    assert result.hyperparameters == {"order": order}
    assert ts.analysis()["hyperparameters"] == result.hyperparameters
    assert result.metadata["converged"] is True
    description = describe_model(ts)
    assert describe_model(ts.model_).canonical == description.canonical
    assert render(parse(description.canonical)) == description.canonical
    payload = json.loads(json.dumps(description.to_dict(), allow_nan=False))
    restored = ModelDescription.from_dict(payload)
    assert restored == description
    assert isinstance(description.ast, Recurrence) == bool(order[2])
    assert payload["schema_version"] == (5 if order[2] else 4)
    np.testing.assert_allclose(execute(restored.canonical, ts.X_supervised_), expected,
                               atol=0.03, rtol=0.02)
    local = ts.X_supervised_[:, description.feature_indices]
    np.testing.assert_allclose(ts.model_.predict(local), expected, atol=1e-6)
    assert ts.components()["surfeit"] == ts.mismodel_.surfeit_.surfeit_string(description.canonical)
    analysis = Surfeit(y_type="numeric").fit_y(ts.y_supervised_).model_analysis(ts.model_)
    assert analysis["surfeit"] == ts.components()["surfeit"]
    assert analysis["selected_features"] == ts.selected_feature_indices_
    assert ts.components()["inaccuracy"] == ts.mismodel_.inaccuracy_.inaccuracy_predictions(expected)
    assert ts.selected_feature_indices_ == list(range(window if q else p + d))
    assert result.metadata["subset_semantics"] == ("diagnostic_proxy" if q else "lag_inputs")


def test_integration_preserves_level_under_parameter_rounding():
    y = 10000 + series()
    ts = arima((1, 1, 0)).fit(y)
    predicted = execute(describe_model(ts).ast, ts.X_supervised_)
    np.testing.assert_allclose(predicted, ts.fitted_values()[3:], atol=0.005, rtol=0)


def test_filter_replays_new_history_without_exogenous_features_or_future_values():
    y = series()
    ts = arima((0, 1, 1)).fit(y, np.column_stack([y * 2, np.ones_like(y)]))
    assert ts.selected_feature_names_ == ["y_lag_1", "y_lag_2", "y_lag_3"]
    with pytest.raises(ValueError, match="exogenous"):
        ts.forecast(2, X_future=np.ones((2, 2)))
    new = np.random.default_rng(3).normal(size=60).cumsum()
    X = LaggedRepresentationBuilder.to_supervised(y=new, X=None, window_size=3).X
    reference = ts.model_.result_.apply(new, refit=False).fittedvalues[3:]
    np.testing.assert_allclose(ts.model_.predict(X), reference)
    ast = describe_model(ts).ast
    predicted = execute(ast, X)
    np.testing.assert_allclose(predicted, reference, atol=0.03, rtol=0.02)
    np.testing.assert_array_equal(execute(ast, X[:20]), predicted[:20])
    with pytest.raises(ValueError, match="overlapping"):
        execute(ast, X[::-1])
    with pytest.raises(ValueError, match="out of bounds"):
        execute(ast, X[:, :2])
    mapped = describe_model(ts.model_, feature_indices=[3, 1, 0])
    np.testing.assert_array_equal(execute(mapped.ast, np.column_stack([X[:, 2], X[:, 1], new[3:], X[:, 0]])),
                                  predicted)


def test_recurrence_has_bounded_numeric_state_and_validated_schema():
    text = "recurrence([x0],0,[1],[[1]],[1],[[1]])"
    np.testing.assert_array_equal(execute(text, [[3], [4], [2]]), [3, 4, 2])
    for invalid in ("1+" + text, text.replace("[x0]", "[x0,x0]"),
                    text.replace("[[1]]", "[[x0]]"), text.replace("[[1]]", "[[1,2]]")):
        with pytest.raises(ValueError):
            parse(invalid)
    payload = ModelDescription("filter", parse(text)).to_dict()
    payload["schema_version"] = 4
    with pytest.raises(ValueError, match="schema"):
        ModelDescription.from_dict(payload)


def test_search_skips_failures_and_respects_iteration_budget(monkeypatch):
    calls = []

    def failed_fit(self, y, order):
        calls.append((len(y), self.max_iter, order))
        if order[2]:
            raise np.linalg.LinAlgError("singular")
        return SimpleNamespace(mle_retvals={"converged": False, "iterations": 7})

    monkeypatch.setattr(searchers.ARIMASearcher, "_fit", failed_fit)
    y = series()
    ts = arima((1, 0, 0), (0, 1, 1), max_iter=7)
    with pytest.raises(ValueError, match="No eligible forecast candidate"):
        ts.fit(y)
    assert calls == [(len(y), 7, (1, 0, 0)), (len(y), 7, (0, 1, 1))]
    assert [item["reason"] for item in ts.diagnostics_] == ["not_converged", "fit_failed"]


def test_ineligible_descriptions_are_excluded_from_competition(monkeypatch):
    def replay(ast, X):
        return np.zeros(len(X)) if isinstance(ast, Recurrence) else execute(ast, X)

    monkeypatch.setattr("mnplib.models.artifacts.execute", replay)
    ts = TimeSeries(window_size=1, models=["arima", "moving_average"],
                    search_options={"arima": {"orders": [(1, 1, 0), (0, 1, 1)]}}).fit(series())
    assert ts.model_name_ == "moving_average_1"
    assert [item["reason"] for item in ts.diagnostics_] == [
        "insufficient_lag_window", "description_fidelity_failed"
    ]


def test_short_series_reports_unavailable_order():
    ts = arima((0, 1, 2), window=1)
    with pytest.raises(ValueError, match="insufficient_observations"):
        ts.fit(series()[:7])
    assert ts.diagnostics_[0]["order"] == (0, 1, 2)


@pytest.mark.parametrize("orders", [[], [(-1, 0, 0)], [(1, 0.5, 1)], [(1, True, 1)], [1]])
def test_invalid_orders_are_rejected(orders):
    with pytest.raises(ValueError, match="ARIMA order"):
        arima(*orders).fit(series())
