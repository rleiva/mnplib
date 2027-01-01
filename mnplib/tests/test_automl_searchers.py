"""
Tests for nescience-guided AutoML searchers.

The tests in this module focus on the internal search policy used by the
AutoML estimators. They intentionally avoid conventional train/test validation
checks, because the current AutoML design evaluates fitted candidates through
the explicit nescience artifact workflow.
"""

from __future__ import annotations

import inspect
import pathlib

import numpy as np
from mnplib.models.language import parse, render, execute
import pandas as pd
import pytest

from sklearn.datasets import make_classification, make_regression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import LinearSVC, LinearSVR
from sklearn.tree import DecisionTreeClassifier

from mnplib.automl import CandidateEvaluator
from mnplib.automl.searchers import (
    DecisionTreePruningSearcher,
    LinearSVRSearcher,
    MLPClassifierSearch,
    MLPRegressorSearch,
    SearchContext,
)
from mnplib.classifier import (
    SUPPORTED_MODELS as CLASSIFIER_SUPPORTED_MODELS,
    NescienceClassifier,
)
from mnplib.miscoding import Miscoding
from mnplib.nescience import Nescience
from mnplib.regressor import (
    SUPPORTED_MODELS as REGRESSOR_SUPPORTED_MODELS,
    NescienceRegressor,
)


FAST_MLP = {
    "max_candidates": 1,
    "solver": "lbfgs",
    "max_iter": 1000,
    "initial_features": 1,
}

COMMON_RESULT_COLUMNS = {
    "candidate",
    "family",
    "model_type",
    "hyperparameters",
    "nescience",
    "deficiency",
    "surplus",
    "inaccuracy",
    "surfeit",
    "native_estimator_score",
    "selected_features",
    "n_selected_features",
    "description_length",
    "is_reliable",
    "failure_reason",
    "resolved_n_bins",
    "n_samples",
    "n_observed_joint_states",
    "mean_joint_occupancy",
    "n_singleton_joint_states",
    "singleton_state_fraction",
    "singleton_sample_fraction",
}

MODEL_SPECIFIC_COLUMNS = {
    "hidden_layer_sizes",
    "var_smoothing",
    "ccp_alpha",
    "solver",
    "alpha",
    "converged",
}


def _classification_context(X, y):
    """
    Build the minimal search context needed by classification searchers.
    """
    metric = Nescience(
        X_type="numeric",
        y_type="categorical",
    ).fit(X, y)

    feature_names = [f"x{i}" for i in range(X.shape[1])]

    evaluator = CandidateEvaluator(
        X=X,
        y=y,
        nescience=metric,
        feature_names=feature_names,
    )

    return SearchContext(
        X=X,
        y=y,
        feature_names=feature_names,
        evaluator=evaluator,
        task="classification",
        random_state=42,
    )


def _repo_root() -> pathlib.Path:
    """
    Locate the repository root from the test file location.
    """
    current = pathlib.Path(__file__).resolve()

    for parent in (current.parent, *current.parents):
        if (parent / "mnplib").is_dir():
            return parent

    raise RuntimeError("Could not locate the repository root.")


def _base_estimator(model):
    """
    Return the underlying sklearn estimator when a wrapper is used.
    """
    return getattr(model, "estimator", model)


def _assert_common_result_frame(df):
    assert COMMON_RESULT_COLUMNS.issubset(df.columns)
    assert "metadata" not in df.columns
    assert "candidate_source" not in df.columns
    assert "support_level" not in df.columns
    assert "searched_hyperparameters" not in df.columns
    assert "n_input_features" not in df.columns
    assert "n_features_in_use" not in df.columns
    assert "n_features_used" not in df.columns
    assert "model_string" not in df.columns
    assert df["hyperparameters"].map(
        lambda value: isinstance(value, dict)
    ).all()
    assert (
        df["n_selected_features"]
        == df["selected_features"].map(len)
    ).all()
    for forbidden in MODEL_SPECIFIC_COLUMNS:
        assert forbidden not in df.columns


def test_classifier_default_uses_all_supported_internal_model_families():
    X, y = make_classification(
        n_samples=40,
        n_features=4,
        n_informative=2,
        n_redundant=0,
        random_state=42,
    )

    clf = NescienceClassifier(random_state=42, search_options={'mlp': FAST_MLP}).fit(X, y)

    assert clf.model_names_ == CLASSIFIER_SUPPORTED_MODELS


def test_regressor_default_uses_all_supported_internal_model_families():
    X, y = make_regression(
        n_samples=40,
        n_features=4,
        n_informative=2,
        random_state=42,
    )

    reg = NescienceRegressor(random_state=42, search_options={'mlp': FAST_MLP}).fit(X, y)

    assert reg.model_names_ == REGRESSOR_SUPPORTED_MODELS


def test_component_weight_are_available_on_both_automl_classes():
    assert "weight" in inspect.signature(NescienceClassifier).parameters
    assert "weight" in inspect.signature(NescienceRegressor).parameters


def test_regressor_exposes_classifier_parallel_public_methods():
    public_methods = {
        "fit",
        "predict",
        "score",
        "nescience",
        "components",
        "analysis",
        "model_description",
        "results_dataframe",
    }

    for method_name in public_methods:
        assert callable(getattr(NescienceClassifier, method_name))
        assert callable(getattr(NescienceRegressor, method_name))

    assert not hasattr(NescienceRegressor, "predict_proba")


def test_internal_classifier_searchers_are_nescience_guided_and_include_mlp():
    clf = NescienceClassifier(search_options={'mlp': FAST_MLP})

    assert [searcher.family for searcher in clf._resolve_searchers()] == [
        "decision_tree_classifier",
        "logistic_regression",
        "linear_svc",
        "polynomial_svc",
        "naive_bayes",
        "mlp_classifier",
    ]


def test_internal_regressor_searchers_are_nescience_guided_and_include_mlp():
    reg = NescienceRegressor(search_options={'mlp': FAST_MLP})

    assert [searcher.family for searcher in reg._resolve_searchers()] == [
        "linear_regression",
        "decision_tree_regressor",
        "linear_svr",
        "polynomial_svr",
        "mlp_regressor",
    ]


def test_no_ensembles_in_internal_automl_search():
    clf_families = {
        searcher.family
        for searcher in NescienceClassifier(search_options={'mlp': FAST_MLP})._resolve_searchers()
    }
    reg_families = {
        searcher.family
        for searcher in NescienceRegressor(search_options={'mlp': FAST_MLP})._resolve_searchers()
    }

    forbidden_fragments = {
        "forest",
        "extra",
        "boost",
        "bagging",
        "adaboost",
        "voting",
        "stacking",
    }

    assert not any(
        fragment in family
        for family in clf_families | reg_families
        for fragment in forbidden_fragments
    )


def test_classifier_can_select_decision_tree_only():
    clf = NescienceClassifier(models=["decision_tree"])

    assert [searcher.family for searcher in clf._resolve_searchers()] == [
        "decision_tree_classifier",
    ]


def test_classifier_can_select_decision_tree_and_logistic_regression():
    clf = NescienceClassifier(
        models=["decision_tree", "logistic_regression"],
    )

    assert [searcher.family for searcher in clf._resolve_searchers()] == [
        "decision_tree_classifier",
        "logistic_regression",
    ]


def test_classifier_rejects_single_model_string():
    with pytest.raises((TypeError, ValueError), match="models"):
        NescienceClassifier(models="decision_tree")._resolve_searchers()


def test_classifier_invalid_model_name_raises_value_error():
    with pytest.raises(ValueError, match="random_forest"):
        NescienceClassifier(models=["random_forest"])._resolve_searchers()


def test_classifier_candidate_mapping_is_rejected():
    with pytest.raises(TypeError, match="candidates"):
        NescienceClassifier(
            candidates={
                "tree": DecisionTreeClassifier(max_depth=2, random_state=42),
            },
        )._resolve_searchers()


def test_classifier_candidate_sequence_is_rejected():
    with pytest.raises(TypeError, match="candidates"):
        NescienceClassifier(
            candidates=[DecisionTreeClassifier(max_depth=2, random_state=42)],
        )._resolve_searchers()


def test_regressor_can_select_decision_tree_only():
    reg = NescienceRegressor(models=["decision_tree"])

    assert [searcher.family for searcher in reg._resolve_searchers()] == [
        "decision_tree_regressor",
    ]


def test_regressor_can_select_decision_tree_and_linear_regression():
    reg = NescienceRegressor(
        models=["decision_tree", "linear_regression"],
    )

    assert [searcher.family for searcher in reg._resolve_searchers()] == [
        "decision_tree_regressor",
        "linear_regression",
    ]


def test_regressor_rejects_single_model_string():
    with pytest.raises((TypeError, ValueError), match="models"):
        NescienceRegressor(models="decision_tree")._resolve_searchers()


def test_regressor_invalid_model_name_raises_value_error():
    with pytest.raises(ValueError, match="random_forest"):
        NescienceRegressor(models=["random_forest"])._resolve_searchers()


def test_regressor_candidate_mapping_is_rejected():
    with pytest.raises(TypeError, match="candidates"):
        NescienceRegressor(
            candidates={
                "tree": DecisionTreeClassifier(max_depth=2, random_state=42),
            },
        )._resolve_searchers()


def test_regressor_candidate_sequence_is_rejected():
    with pytest.raises(TypeError, match="candidates"):
        NescienceRegressor(
            candidates=[DecisionTreeClassifier(max_depth=2, random_state=42)],
        )._resolve_searchers()


def test_decision_tree_pruning_path_search_skips_duplicate_structures(monkeypatch):
    X, y = make_classification(
        n_samples=60,
        n_features=4,
        n_informative=2,
        n_redundant=0,
        random_state=42,
    )

    searcher = DecisionTreePruningSearcher(
        DecisionTreeClassifier,
        random_state=42,
    )
    monkeypatch.setattr(searcher, "_unique_alphas", lambda alphas: [0.0, 0.0])

    report = searcher.search(_classification_context(X, y))

    assert 1 <= len(report.results) <= X.shape[1]
    assert all(result.is_reliable for result in report.results)
    assert report.diagnostics
    assert all(
        row["reason"] == "duplicate_tree_structure"
        for row in report.diagnostics
    )


def test_linear_regression_feature_prefix_search_evaluates_finite_prefixes():
    X, y = make_regression(
        n_samples=70,
        n_features=5,
        n_informative=3,
        noise=0.2,
        random_state=42,
    )

    reg = NescienceRegressor(random_state=42, search_options={'mlp': FAST_MLP}).fit(X, y)

    linear_results = [
        result
        for result in reg.results_
        if result.family == "linear_regression"
    ]

    assert [
        len(result.model.selected_features)
        for result in linear_results
    ] == list(range(1, len(reg.nescience_.miscoding_.rank_features()) + 1))
    assert linear_results
    assert all(np.isfinite(result.nescience) for result in linear_results)
    assert any(not result.is_reliable for result in linear_results)
    assert all(
        not hasattr(result, "metadata")
        for result in linear_results
    )
    assert all(result.hyperparameters == {} for result in linear_results)


def test_automl_uses_feature_ranking_for_prefix_search(monkeypatch):
    X, y = make_classification(
        n_samples=60,
        n_features=4,
        n_informative=2,
        n_redundant=0,
        random_state=42,
    )

    calls = {"rank": 0}
    original_rank_features = Miscoding.rank_features

    def spy_rank_features(self, *args, **kwargs):
        calls["rank"] += 1
        return original_rank_features(self, *args, **kwargs)

    def fail_select_features(self, *args, **kwargs):
        raise AssertionError("AutoML prefix search should use rank_features().")

    monkeypatch.setattr(Miscoding, "rank_features", spy_rank_features)
    monkeypatch.setattr(Miscoding, "select_features", fail_select_features)

    clf = NescienceClassifier(
        models=["logistic_regression"],
        random_state=42,
    ).fit(X, y)

    assert calls["rank"] > 0
    assert [
        len(result.model.selected_features)
        for result in clf.results_
        if result.family == "logistic_regression"
    ] == [1, 2, 3, 4]


def test_automl_estimators_fit_with_adaptive_miscoding():
    Xc, yc = make_classification(
        n_samples=60,
        n_features=4,
        n_informative=2,
        n_redundant=0,
        random_state=42,
    )
    clf = NescienceClassifier(
        models=["logistic_regression"],
        random_state=42,
    ).fit(Xc, yc)

    Xr, yr = make_regression(
        n_samples=60,
        n_features=4,
        n_informative=2,
        noise=0.1,
        random_state=42,
    )
    reg = NescienceRegressor(
        models=["linear_regression"],
        random_state=42,
    ).fit(Xr, yr)

    for estimator in [clf, reg]:
        df = estimator.results_dataframe()

        _assert_common_result_frame(df)
        assert df["nescience"].is_monotonic_increasing
        assert df.iloc[0]["candidate"] == estimator.best_candidate_name_
        assert estimator.best_nescience_ == pytest.approx(df.iloc[0]["nescience"])
        assert estimator.best_result_.is_reliable is True


@pytest.mark.filterwarnings("error:nescience_model.*:RuntimeWarning")
def test_automl_orders_finite_candidates_by_nescience():
    X, y = make_classification(
        n_samples=60,
        n_features=4,
        n_informative=2,
        n_redundant=0,
        random_state=42,
    )

    clf = NescienceClassifier(
        models=["linear_svc", "logistic_regression"],
        random_state=42,
    ).fit(X, y)
    df = clf.results_dataframe()

    assert clf.best_result_.family == "linear_svc"
    assert clf.best_result_.is_reliable is False
    assert df["nescience"].is_monotonic_increasing
    assert np.isfinite(df["nescience"]).all()
    assert df.iloc[0]["candidate"] == clf.best_candidate_name_
    assert df.iloc[0]["failure_reason"] == "joint_distribution_too_sparse"
    for row in df.itertuples():
        expected = clf.nescience_.miscoding_.subset_analysis(row.selected_features)["resolved_n_bins"]
        assert row.resolved_n_bins == expected
    assert clf.analysis()["resolved_n_bins"] == clf.best_result_.subset_diagnostics["resolved_n_bins"]


def test_automl_selects_finite_candidate_and_warns_when_all_are_unreliable():
    X, y = make_classification(
        n_samples=60,
        n_features=4,
        n_informative=2,
        n_redundant=0,
        random_state=42,
    )

    with pytest.warns(RuntimeWarning, match="sparsely populated") as caught:
        classifier = NescienceClassifier(
            models=["linear_svc"],
            random_state=42,
        ).fit(X, y)
    assert len(caught) == 1
    assert not classifier.best_result_.is_reliable
    assert np.isfinite(classifier.best_result_.nescience)


def test_automl_evaluates_prefixes_beyond_strict_selection():
    y_class = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    X_class = np.column_stack(
        [
            y_class,
            1 - y_class,
            np.array([0, 1, 0, 1, 1, 0, 1, 0]),
        ]
    )
    strict_class = Miscoding(
        X_type="categorical",
        y_type="categorical",
    ).fit(X_class, y_class).select_features(return_details=True)

    clf = NescienceClassifier(
        models=["logistic_regression"],
        X_type="categorical",
        random_state=42,
    ).fit(X_class, y_class)
    classifier_prefix_lengths = [
        len(result.model.selected_features)
        for result in clf.results_
        if result.family == "logistic_regression"
    ]

    assert len(strict_class["selected_features"]) == 1
    assert max(classifier_prefix_lengths) > len(
        strict_class["selected_features"]
    )
    assert clf.best_result_.nescience == pytest.approx(
        min(result.nescience for result in clf.results_)
    )

    y_reg = np.tile([0.0, 1.0], 50)
    X_reg = np.column_stack(
        [
            y_reg,
            1.0 - y_reg,
            np.tile([0.0, 0.0, 1.0, 1.0], 25),
        ]
    )
    strict_reg = Miscoding(
        X_type="numeric",
        y_type="numeric",
    ).fit(X_reg, y_reg).select_features(return_details=True)

    reg = NescienceRegressor(
        models=["linear_regression"],
        X_type="numeric",
        random_state=42,
    ).fit(X_reg, y_reg)
    regressor_prefix_lengths = [
        len(result.model.selected_features)
        for result in reg.results_
        if result.family == "linear_regression"
    ]

    assert len(strict_reg["selected_features"]) == 1
    assert max(regressor_prefix_lengths) > len(strict_reg["selected_features"])
    assert reg.best_result_.nescience == pytest.approx(
        min(result.nescience for result in reg.results_)
    )


def test_max_feature_prefixes_limits_prefix_candidates():
    Xc, yc = make_classification(
        n_samples=60,
        n_features=4,
        n_informative=2,
        n_redundant=0,
        random_state=42,
    )
    clf = NescienceClassifier(
        models=["logistic_regression"],
        random_state=42,
        max_feature_prefixes=2,
    ).fit(Xc, yc)

    assert [
        len(result.model.selected_features)
        for result in clf.results_
        if result.family == "logistic_regression"
    ] == [1, 2]

    Xr, yr = make_regression(
        n_samples=60,
        n_features=4,
        n_informative=2,
        noise=0.1,
        random_state=42,
    )
    reg = NescienceRegressor(
        models=["linear_regression"],
        random_state=42,
        max_feature_prefixes=2,
    ).fit(Xr, yr)

    assert [
        len(result.model.selected_features)
        for result in reg.results_
        if result.family == "linear_regression"
    ] == [1, 2]


def test_logistic_regression_feature_prefix_search_evaluates_finite_prefixes():
    X, y = make_classification(
        n_samples=70,
        n_features=4,
        n_informative=2,
        n_redundant=0,
        random_state=42,
    )

    clf = NescienceClassifier(
        models=["logistic_regression"],
        random_state=42,
    ).fit(X, y)

    logistic_results = [
        result
        for result in clf.results_
        if result.family == "logistic_regression"
    ]

    assert [
        len(result.model.selected_features)
        for result in logistic_results
    ] == list(range(1, len(clf.nescience_.miscoding_.rank_features()) + 1))
    assert logistic_results
    assert all(np.isfinite(result.nescience) for result in logistic_results)
    assert any(not result.is_reliable for result in logistic_results)
    assert all(
        result.hyperparameters == {
            "C": np.inf,
            "solver": "lbfgs",
            "max_iter": 1000,
        }
        for result in logistic_results
    )
    assert all(
        not hasattr(result, "metadata")
        for result in logistic_results
    )
    assert all(
        render(parse(result.artifacts.model_string)) == result.artifacts.model_string
        for result in logistic_results
    )


def test_linear_svm_searchers_remain_internal_candidates():
    Xc = np.random.default_rng(42).integers(0, 2, size=(160, 4)).astype(float)
    yc = (Xc[:, 0] + Xc[:, 1] > 0).astype(int)
    clf = NescienceClassifier(
        models=["linear_svc"],
        random_state=42,
    ).fit(Xc, yc)

    Xr, yr = make_regression(
        n_samples=60,
        n_features=4,
        n_informative=2,
        noise=0.1,
        random_state=42,
    )
    reg = NescienceRegressor(models=['linear_svr'], random_state=42, search_options={'mlp': FAST_MLP}).fit(Xr, yr)

    svc_results = [
        result
        for result in clf.results_
        if result.family == "linear_svc"
    ]
    svr_results = [
        result
        for result in reg.results_
        if result.family == "linear_svr"
    ]

    assert svc_results
    assert svr_results
    assert all(isinstance(_base_estimator(result.model), LinearSVC) for result in svc_results)
    assert all(isinstance(_base_estimator(result.model), LinearSVR) for result in svr_results)
    assert [
        len(result.model.selected_features)
        for result in svr_results
    ] == list(range(1, len(reg.nescience_.miscoding_.rank_features()) + 1))
    assert all(np.isfinite(result.nescience) for result in svc_results + svr_results)
    assert all(
        result.name == f"linear_svr_prefix_{index}"
        for index, result in enumerate(svr_results, start=1)
    )
    assert all(
        result.hyperparameters == {
            "C": 1.0,
            "epsilon": 0.0,
            "max_iter": 5000,
            "tol": 1e-4,
        }
        for result in svr_results
    )
    assert all(
        render(parse(result.artifacts.model_string)) == result.artifacts.model_string
        for result in svc_results + svr_results
    )


def test_linear_svr_searcher_uses_fixed_prefix_policy():
    parameters = inspect.signature(LinearSVRSearcher).parameters

    assert "C_values" not in parameters
    assert "epsilon_values" not in parameters
    assert {"C", "epsilon", "max_iter", "tol"}.issubset(parameters)


def test_naive_bayes_uses_gaussian_feature_prefixes_only():
    X, y = make_classification(
        n_samples=60,
        n_features=4,
        n_informative=2,
        n_redundant=0,
        random_state=42,
    )

    clf = NescienceClassifier(
        models=["naive_bayes"],
        random_state=42,
    ).fit(X, y)

    nb_results = [
        result
        for result in clf.results_
        if result.family == "naive_bayes"
    ]

    assert [
        len(result.model.selected_features)
        for result in nb_results
    ] == [1, 2, 3, 4]
    assert all(np.isfinite(result.nescience) for result in nb_results)
    assert any(not result.is_reliable for result in nb_results)
    assert all(set(result.hyperparameters) == {"var_smoothing"} for result in nb_results)
    assert all(
        result.hyperparameters["var_smoothing"] == pytest.approx(1e-9)
        for result in nb_results
    )
    assert all(isinstance(_base_estimator(result.model), GaussianNB) for result in nb_results)
    assert all(
        render(parse(result.artifacts.model_string)) == result.artifacts.model_string
        for result in nb_results
    )


def test_mlp_search_is_internal_bounded_and_serializes_executable_predictor():
    X, y = make_classification(
        n_samples=45,
        n_features=3,
        n_informative=2,
        n_redundant=0,
        random_state=42,
    )

    clf = NescienceClassifier(models=['mlp'], random_state=42, search_options={'mlp': FAST_MLP}).fit(X, y)

    mlp_results = [
        result
        for result in clf.results_
        if result.family == "mlp_classifier"
    ]

    assert len(mlp_results) == 1
    assert "hidden_layer_sizes" in mlp_results[0].hyperparameters
    assert "activation" not in mlp_results[0].hyperparameters
    assert not hasattr(mlp_results[0], "metadata")

    model_string = mlp_results[0].artifacts.model_string

    assert "sum(" in model_string
    assert " for j0 in range(" in model_string
    assert render(parse(model_string)) == model_string
    np.testing.assert_array_equal(execute(model_string, X), mlp_results[0].artifacts.predictions)


@pytest.mark.parametrize("searcher_type", [MLPClassifierSearch, MLPRegressorSearch])
def test_mlp_search_has_no_activation_parameter(searcher_type):
    assert "activation" not in inspect.signature(searcher_type).parameters
    assert not hasattr(searcher_type(), "activation")
    with pytest.raises(TypeError, match="activation"):
        searcher_type(activation="relu")


@pytest.mark.parametrize("estimator_type", [NescienceClassifier, NescienceRegressor])
def test_mlp_search_options_reject_activation(estimator_type):
    estimator = estimator_type(models=["mlp"], search_options={"mlp": {"activation": "relu"}})
    with pytest.raises(ValueError, match="activation"):
        estimator._resolve_searchers()


@pytest.mark.parametrize("estimator_type", [NescienceClassifier, NescienceRegressor])
def test_mlp_relu_search_explores_features_layers_and_units(estimator_type):
    X = np.tile([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]], (30, 1))
    y = (X[:, 0] > 0).astype(int) if estimator_type is NescienceClassifier else X[:, 0]
    estimator = estimator_type(models=["mlp"], random_state=2, search_options={"mlp": {
        "initial_features": 1, "initial_hidden_units": 2, "layer_width": 2,
        "max_candidates": 4, "max_hidden_layers": 2, "max_units_per_layer": 3,
        "solver": "lbfgs", "max_iter": 1000,
    }}).fit(X, y)
    states = set()
    for result in estimator.results_:
        model = _base_estimator(result.model)
        states.add((model.n_features_in_, model.hidden_layer_sizes))
        assert model.activation == "relu"
        assert "activation" not in result.hyperparameters
        assert "activation" not in result.name and "relu" not in result.name
        assert result.artifacts.description.metadata["activations"] == (
            *("relu" for _ in model.hidden_layer_sizes), model.out_activation_,
        )
        assert render(parse(result.artifacts.model_string)) == result.artifacts.model_string
    assert states == {(1, (2,)), (2, (2,)), (1, (2, 2)), (1, (3,))}
    for move in ("initial", "add_feature", "add_layer", "add_unit"):
        assert any(f"_{move}_" in result.name for result in estimator.results_)
    assert all("activation" not in parameters
               for parameters in estimator.results_dataframe()["hyperparameters"])


def test_classifier_and_regressor_public_workflows_and_results_columns():
    Xc, yc = make_classification(
        n_samples=60,
        n_features=4,
        n_informative=2,
        n_redundant=0,
        random_state=42,
    )
    clf = NescienceClassifier(
        models=["decision_tree", "logistic_regression"],
        random_state=42,
    ).fit(pd.DataFrame(Xc, columns=list("abcd")), yc)

    Xr, yr = make_regression(
        n_samples=60,
        n_features=4,
        n_informative=2,
        noise=0.1,
        random_state=42,
    )
    reg = NescienceRegressor(random_state=42, search_options={'mlp': FAST_MLP}).fit(Xr, yr)

    for estimator, X in [(clf, Xc), (reg, Xr)]:
        assert estimator.predict(X[:5]).shape == (5,)
        assert estimator.nescience() >= 0.0
        assert set(estimator.components()) == {
            "deficiency",
            "surplus",
            "inaccuracy",
            "surfeit",
        }
        explanation = estimator.analysis()
        assert explanation["candidate"] == estimator.best_candidate_name_
        assert "n_input_features" not in explanation
        assert "n_features_in_use" not in explanation
        assert estimator.model_ is estimator.model_

        df = estimator.results_dataframe()

        _assert_common_result_frame(df)
        assert df["nescience"].is_monotonic_increasing
        assert df.iloc[0]["candidate"] == estimator.best_candidate_name_
        assert estimator.best_nescience_ == pytest.approx(df.iloc[0]["nescience"])


def test_explicit_artifact_workflow_is_preserved(monkeypatch):
    Xc, yc = make_classification(
        n_samples=50,
        n_features=4,
        n_informative=2,
        n_redundant=0,
        random_state=42,
    )

    import mnplib.automl.evaluator as evaluator_module

    calls = []
    original = evaluator_module.sklearn_model_artifacts

    def spy(model, X_adapter, *, feature_names=None, feature_indices=None):
        artifacts = original(
            model,
            X_adapter,
            feature_names=feature_names,
            feature_indices=feature_indices,
        )
        calls.append(artifacts.to_nescience_kwargs())
        return artifacts

    monkeypatch.setattr(evaluator_module, "sklearn_model_artifacts", spy)

    NescienceClassifier(
        models=["decision_tree"],
    ).fit(Xc, yc)

    Xr, yr = make_regression(
        n_samples=50,
        n_features=4,
        n_informative=2,
        random_state=42,
    )
    NescienceRegressor(
        models=["linear_regression"],
    ).fit(Xr, yr)

    assert calls
    assert all(
        set(call) == {"subset", "predictions", "model_string"}
        for call in calls
    )


def test_no_train_test_split_or_cross_validation_inside_automl_source():
    root = _repo_root()

    sources = "\n".join(
        (root / path).read_text(encoding="utf-8")
        for path in [
            "mnplib/classifier.py",
            "mnplib/regressor.py",
            "mnplib/automl/searchers/logistic.py",
            "mnplib/automl/searchers/linear_models.py",
            "mnplib/automl/searchers/linear_svm.py",
            "mnplib/automl/searchers/neural_network.py",
        ]
        if (root / path).exists()
    )

    assert "train_test_split" not in sources
    assert "cross_val" not in sources
    assert "KFold" not in sources
