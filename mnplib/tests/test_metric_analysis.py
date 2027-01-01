"""Information-based analysis reports and dimensionally valid surfeit."""

import zlib

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier

from mnplib import Inaccuracy, Nescience, Surfeit
from mnplib.inaccuracy import model_analysis as inaccuracy_model_analysis
from mnplib.inaccuracy import prediction_analysis
from mnplib.surfeit import description_analysis
from mnplib.surfeit import model_analysis as surfeit_model_analysis
from mnplib.utils import empirical_distribution_array


INACCURACY_FIELDS = {
    "inaccuracy", "n_samples", "y_type", "resolved_n_bins",
    "target_code_length_bits", "prediction_code_length_bits", "joint_code_length_bits",
    "n_observed_joint_states", "mean_joint_occupancy", "n_singleton_joint_states",
    "singleton_state_fraction", "singleton_sample_fraction", "is_reliable", "failure_reason",
}


def test_categorical_prediction_analysis_reports_code_lengths_and_counts():
    y = np.array([0, 0, 1, 1])
    predictions = np.array([0, 1, 1, 1])
    metric = Inaccuracy().fit_y(y)
    report = metric.prediction_analysis(predictions)

    assert report["y_type"] == "categorical"
    assert report["resolved_n_bins"] is None
    assert report["n_samples"] == 4
    assert report["target_code_length_bits"] == 4
    assert report["prediction_code_length_bits"] == pytest.approx(3.2451124978365313)
    assert report["joint_code_length_bits"] == 6
    assert report["n_observed_joint_states"] == 3
    assert report["mean_joint_occupancy"] == pytest.approx(4 / 3)
    assert report["n_singleton_joint_states"] == 2
    assert report["singleton_state_fraction"] == pytest.approx(2 / 3)
    assert report["singleton_sample_fraction"] == 2 / 4
    assert report["is_reliable"] is False
    assert report["failure_reason"] == "joint_distribution_too_sparse"
    assert report["inaccuracy"] == pytest.approx(metric.inaccuracy_predictions(predictions))
    assert set(report) == INACCURACY_FIELDS
    assert report == prediction_analysis(predictions, y=y)


def test_numeric_prediction_analysis_reports_code_lengths_and_resolved_bins():
    expected_bins = 3
    y = np.array([0., 1., 2., 3.])
    predictions = np.array([0., 2., 1., 5.])
    metric = Inaccuracy(y_type="numeric").fit_y(y)
    report = metric.prediction_analysis(predictions)

    assert report["y_type"] == "numeric"
    assert report["resolved_n_bins"] == expected_bins
    assert set(report) == INACCURACY_FIELDS
    assert report["inaccuracy"] == pytest.approx(metric.inaccuracy_predictions(predictions))
    for key, columns in [("target_code_length_bits", [y]),
                         ("prediction_code_length_bits", [predictions]),
                         ("joint_code_length_bits", [predictions, y])]:
        summary = empirical_distribution_array(np.column_stack(columns), n_bins=expected_bins)
        assert report[key] == pytest.approx(summary.code_length)
    assert report == prediction_analysis(predictions, y=y, y_type="numeric")


def test_label_permutation_preserves_target_information():
    y = np.array(["a", "a", "b", "b"])
    predictions = np.array(["b", "b", "a", "a"])
    report = Inaccuracy().fit_y(y).prediction_analysis(predictions)

    assert report["inaccuracy"] == 0.
    assert report["is_reliable"] is True
    assert report["failure_reason"] is None
    assert set(report) == INACCURACY_FIELDS


def test_perfect_predictions_can_have_sparse_joint_support():
    y = np.arange(30)
    report = Inaccuracy(y_type="categorical").fit_y(y).prediction_analysis(y)

    assert report["n_observed_joint_states"] == 30
    assert report["mean_joint_occupancy"] == 1.
    assert report["singleton_state_fraction"] == 1.
    assert report["singleton_sample_fraction"] == 1.
    assert report["inaccuracy"] == 0.
    assert report["is_reliable"] is False
    assert report["failure_reason"] == "joint_distribution_too_sparse"


@pytest.mark.parametrize("predictions,inaccuracy", [([1] * 4, 0.), ([0] * 4, 1.)])
def test_constant_prediction_analysis(predictions, inaccuracy):
    report = Inaccuracy().fit_y([1] * 4).prediction_analysis(predictions)
    assert report["inaccuracy"] == inaccuracy
    assert set(report) == INACCURACY_FIELDS
    assert report["target_code_length_bits"] == 0.
    assert report["joint_code_length_bits"] == 0.
    assert report["singleton_sample_fraction"] == 0.
    assert report["is_reliable"] is True
    assert report["failure_reason"] is None


@pytest.mark.parametrize("y_type", ["numeric", "categorical"])
def test_inaccuracy_reports_contain_only_information_diagnostics(y_type):
    X = np.arange(60).reshape(20, 3)
    if y_type == "numeric":
        y = X[:, 0] * 0.3 + np.sin(X[:, 1])
        model = LinearRegression().fit(X, y)
    else:
        y = np.tile([0, 0, 1, 1], 5)
        model = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y)
    predictions = model.predict(X)
    metric = Inaccuracy(y_type=y_type).fit(X, y)
    reports = [
        metric.prediction_analysis(predictions),
        metric.model_analysis(model),
        prediction_analysis(predictions, y=y, y_type=y_type),
        inaccuracy_model_analysis(model, X=X, y=y, y_type=y_type),
    ]

    for report in reports:
        assert set(report) == INACCURACY_FIELDS
        assert report == reports[0]
        assert 0.0 <= report["inaccuracy"] <= 1.0


def test_model_analysis_uses_fitted_feature_coordinates_and_labels():
    rng = np.random.default_rng(4)
    X = pd.DataFrame(rng.normal(size=(80, 3)), columns=["a", "b", "c"])
    y = 2 * X["c"].to_numpy() + rng.normal(scale=0.01, size=len(X))
    selected = [2, 0]
    local_X = X.iloc[:, selected]
    model = LinearRegression().fit(local_X, y)

    for cls, functional, key in [(Inaccuracy, inaccuracy_model_analysis, "inaccuracy"),
                                  (Surfeit, surfeit_model_analysis, "surfeit")]:
        metric = cls().fit(X, y)
        implicit = metric.model_analysis(model, feature_indices=selected)
        explicit = metric.model_analysis(model, X=local_X, feature_indices=selected,
                                         feature_names=list(local_X.columns))
        assert implicit == explicit
        assert implicit == functional(model, X=X, y=y, feature_indices=selected)
        assert implicit[key] == pytest.approx(
            getattr(metric, f"{key}_model")(model, feature_indices=selected))


def test_inaccuracy_model_analysis_accepts_predictors_without_serializers():
    class Predictor:
        def predict(self, X):
            return np.asarray(X)[:, 0]

    y = np.array([0, 1, 0, 1])
    X = y.reshape(-1, 1)
    metric = Inaccuracy().fit_y(y)
    assert metric.model_analysis(Predictor(), X=X) == metric.prediction_analysis(y)


@pytest.mark.parametrize("cls", [Inaccuracy, Surfeit])
def test_model_analysis_requires_fitted_metric_and_estimator(cls):
    X = np.arange(12).reshape(6, 2)
    y = np.arange(6)
    with pytest.raises(NotFittedError):
        cls().model_analysis(LinearRegression())
    with pytest.raises(NotFittedError):
        cls().fit(X, y).model_analysis(LinearRegression())


def test_analysis_validates_predictions_and_models():
    with pytest.raises(NotFittedError):
        Inaccuracy().prediction_analysis([0, 1])
    metric = Inaccuracy().fit_y([0, 1])
    with pytest.raises(ValueError, match="same number of samples"):
        metric.prediction_analysis([0])
    with pytest.raises(ValueError, match="one-dimensional"):
        metric.prediction_analysis([[0], [1]])
    with pytest.raises(TypeError, match="predict"):
        metric.model_analysis(object(), X=np.zeros((2, 1)))
    model = DummyRegressor().fit(np.zeros((2, 1)), [0, 1])
    with pytest.raises(ValueError, match="Unsupported"):
        Surfeit().fit_y([0, 1]).model_analysis(model)


@pytest.mark.parametrize("n_samples,compressed_bytes,reference_source,reference_bits", [
    (4, 16, "target", 4),
    (200, 16, "compression", 80),
    (80, 16, "both", 80),
    (200, 100, "compression", 160),
    (4, 3, "compression", 0),
])
def test_surfeit_reference_limits_use_bits(n_samples, compressed_bytes,
                                          reference_source, reference_bits, monkeypatch):
    y = np.tile([0, 1], n_samples // 2)
    metric = Surfeit().fit_y(y)
    monkeypatch.setattr(zlib, "compress", lambda data, *, level: b"x" * compressed_bytes)
    report = metric.description_analysis("x" * 20)

    assert report["model_code_length_bits"] == 160
    assert report["compressed_code_length_bits"] == 8 * compressed_bytes
    assert report["target_code_length_bits"] == n_samples
    assert report["reference_code_length_bits"] == reference_bits
    assert report["reference_source"] == reference_source
    assert report["compression_ratio"] == compressed_bytes / 20
    assert report["surfeit"] == pytest.approx(1. - reference_bits / 160)
    assert metric.surfeit_string("x" * 20) == report["surfeit"]


@pytest.mark.parametrize("repetitions", [1, 2, 50, 500])
def test_description_analysis_matches_utf8_zlib_and_functional_api(repetitions):
    text = "predict: \u00e1\n" * repetitions
    y = np.tile([0, 1], 500)
    raw = text.encode("utf-8")
    compressed = zlib.compress(raw, level=9)
    effective_bits = 8 * min(len(raw), max(0, len(compressed) - 6))
    metric = Surfeit().fit_y(y)
    report = metric.description_analysis(text)

    assert report["model_code_length_bits"] == 8 * len(raw)
    assert report["compressed_code_length_bits"] == 8 * len(compressed)
    assert report["effective_compressed_code_length_bits"] == effective_bits
    assert report["reference_code_length_bits"] == min(1000, effective_bits)
    assert report["surfeit"] == pytest.approx(1 - min(1000, effective_bits) / (8 * len(raw)))
    assert report == description_analysis(text, y=y)


def test_description_analysis_constant_target_and_compression_expansion():
    report = Surfeit().fit_y([1] * 4).description_analysis("a")
    assert report["target_code_length_bits"] == 0.
    assert report["reference_source"] == "target"
    assert report["surfeit"] == 1.
    assert report["compression_ratio"] > 1.


def test_description_analysis_requires_fit_and_valid_string():
    with pytest.raises(NotFittedError):
        Surfeit().description_analysis("model")
    metric = Surfeit().fit_y([0, 1])
    with pytest.raises(TypeError, match="model_string"):
        metric.description_analysis(object())
    with pytest.raises(ValueError, match="must not be empty"):
        metric.description_analysis("")


def test_model_analysis_and_nescience_share_corrected_surfeit():
    X = np.tile([[0., 0.], [1., 0.], [0., 1.], [1., 1.]], (50, 1))
    y = X[:, 0] + 2 * X[:, 1]
    model = LinearRegression().fit(X, y)
    report = Surfeit().fit(X, y).model_analysis(model)
    expected = 1 - report["reference_code_length_bits"] / report["model_code_length_bits"]
    explanation = Nescience().fit(X, y).model_analysis(model)

    assert report["model_string"] == explanation["model_string"]
    assert report["surfeit"] == pytest.approx(expected)
    assert explanation["surfeit"] == pytest.approx(expected)
