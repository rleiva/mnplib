"""Structural forecast selection, native filtering and executable descriptions."""

import json
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
from statsmodels.tsa.statespace.structural import UnobservedComponents

from mnplib import Surfeit, TimeSeries, describe_model
from mnplib.models import ModelDescription
from mnplib.models.language import execute, parse, render
from mnplib.timeseries import searchers
from mnplib.timeseries.lagged import LaggedRepresentationBuilder


STRUCTURES = ("local_level", "smooth_trend", "local_linear_trend")


def signal(seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=200).cumsum() + rng.normal(scale=0.8, size=200)


def structural(**options):
    return TimeSeries(window_size=2, models=["state_space"], search_options={"state_space": options})


def test_search_evaluates_three_structures_and_replays_forecasts():
    ts = structural().fit(signal())
    table = ts.results_dataframe()
    assert set(table["candidate"]) == {f"state_space_{model}" for model in STRUCTURES}
    assert table["nescience"].is_monotonic_increasing
    assert np.isfinite(table["nescience"]).all()
    assert table.iloc[0]["candidate"] == ts.model_name_
    assert table.iloc[0]["hyperparameters"] == ts.analysis()["hyperparameters"]
    restored = pickle.loads(pickle.dumps(ts))
    for candidate in table["candidate"]:
        np.testing.assert_array_equal(restored.forecast(4, candidate=candidate),
                                      ts.forecast(4, candidate=candidate))


@pytest.mark.parametrize("structure", STRUCTURES)
def test_structural_forecasts_and_metrics_match_native_model(structure):
    y = signal()
    ts = structural(models=[structure, structure]).fit(y, np.column_stack([y, np.ones_like(y)]))
    reference = UnobservedComponents(y, level=structure.replace("_", " ")).fit(disp=False)
    expected = reference.get_prediction(start=2, end=len(y) - 1).predicted_mean
    assert len(ts.candidate_results_) == 1
    assert ts.best_result_.hyperparameters == {"model": structure}
    assert ts.best_result_.metadata["subset_semantics"] == "diagnostic_proxy"
    assert ts.selected_feature_names_ == ["y_lag_1", "y_lag_2"]
    np.testing.assert_allclose(ts.fitted_values()[2:], expected)
    np.testing.assert_allclose(ts.forecast(8), reference.forecast(8))
    with pytest.raises(ValueError, match="exogenous"):
        ts.forecast(1, X_future=[[1., 2.]])

    description = describe_model(ts)
    assert description.model_type == "UnobservedComponents"
    assert render(parse(description.canonical)) == description.canonical
    payload = json.loads(json.dumps(description.to_dict(), allow_nan=False))
    assert payload["schema_version"] == 6
    assert payload["ast"]["observation_variance"]["value"] >= 0
    restored = ModelDescription.from_dict(payload)
    assert restored == describe_model(ts.model_)
    np.testing.assert_allclose(execute(restored.ast, ts.X_supervised_), expected, atol=0.03, rtol=0.02)
    surfeit = Surfeit(y_type="numeric").fit_y(ts.y_supervised_)
    assert ts.components()["surfeit"] == surfeit.surfeit_model(ts.model_)
    assert ts.components()["inaccuracy"] == ts.mismodel_.inaccuracy_.inaccuracy_predictions(expected)
    assert ts.components()["deficiency"] == ts.miscoding_.deficiency_subset([0, 1])

    # A new series starts from the specified initial covariance, not the fitted final state.
    new = signal(seed=31)
    X = LaggedRepresentationBuilder.to_supervised(y=new, X=None, window_size=2).X
    observed = reference.apply(new, refit=False).fittedvalues[2:]
    np.testing.assert_allclose(ts.model_.predict(X), observed)
    replay = execute(restored.canonical, X)
    np.testing.assert_allclose(replay, observed, atol=0.03, rtol=0.02)
    np.testing.assert_array_equal(replay[:20], execute(restored.ast, X[:20]))


def test_recurrence_accumulates_independent_shocks_and_observation_variance():
    rule = "recurrence([x0],0,[1],[[1]],[[1],[2]],[[2]],2)"
    # The first gain is 2/4. The next prior variance is 1 + 1^2 + 2^2 = 6.
    np.testing.assert_allclose(execute(rule, [[4], [6]]), [2, 5])
    payload = ModelDescription("filter", parse(rule)).to_dict()
    payload["schema_version"] = 5
    with pytest.raises(ValueError, match="schema"):
        ModelDescription.from_dict(payload)
    for invalid in ("-1", "x0", "[2]"):
        with pytest.raises(ValueError, match="observation variance"):
            parse(rule.replace(",2)", f",{invalid})"))
    with pytest.raises(ValueError, match="dimensions"):
        parse(rule.replace("[[1],[2]]", "[[1],[1,2]]"))


def test_scalar_innovation_filter_has_a_compact_description():
    rule = "recurrence([x0],0.00e+00,[1.00e+00],[[1.00e+00]],[1.00e+00],[[1.00e+00]])"
    description = ModelDescription("filter", parse(rule))
    assert description.canonical == rule
    assert description.to_dict()["schema_version"] == 5
    assert "observation_variance" not in description.to_dict()["ast"]


def test_structural_fit_failures_are_reported_per_candidate(monkeypatch):
    calls = []

    def failed_fit(self, maxiter, disp):
        calls.append((maxiter, disp))
        if len(calls) == 1:
            raise np.linalg.LinAlgError("singular")
        return SimpleNamespace(mle_retvals={"converged": False, "iterations": maxiter})

    monkeypatch.setattr(UnobservedComponents, "fit", failed_fit)
    ts = structural(models=["smooth_trend", "local_level"], max_iter=7)
    with pytest.raises(ValueError, match="No eligible forecast candidate"):
        ts.fit(signal())
    assert calls == [(7, False), (7, False)]
    assert [(item["model"], item["reason"]) for item in ts.diagnostics_] == [
        ("smooth_trend", "fit_failed"), ("local_level", "not_converged")
    ]


def test_structural_filter_with_unfaithful_description_is_not_selected(monkeypatch):
    monkeypatch.setattr("mnplib.models.artifacts.execute", lambda ast, X: np.zeros(len(X)))
    ts = structural(models=["local_level"])
    with pytest.raises(ValueError, match="description_fidelity_failed"):
        ts.fit(signal())
    assert ts.diagnostics_[0]["n_mismatched_predictions"] > 0


def test_nonfinite_fit_is_excluded_before_scoring(monkeypatch):
    def nonfinite_fit(self, series, model):
        return SimpleNamespace(mle_retvals={"converged": True}, params=np.array([1., 1.]),
                               fittedvalues=np.full_like(series, np.nan))

    monkeypatch.setattr(searchers.StateSpaceSearcher, "_fit", nonfinite_fit)
    ts = structural(models=["smooth_trend"])
    with pytest.raises(ValueError, match="nonfinite_fit"):
        ts.fit(signal())
    assert not ts.results_


@pytest.mark.parametrize("options", [
    {"models": []}, {"models": "local_level"}, {"models": ["unknown"]},
    {"models": 1}, {"max_iter": 0}, {"max_iter": True},
])
def test_invalid_structural_search_options(options):
    with pytest.raises(ValueError, match="state.space"):
        structural(**options).fit(signal())
