"""
Public time-series estimator based on the Minimum Nescience Principle.

The estimator treats forecasting as model selection over lagged representations.
It builds a supervised lagged matrix, evaluates a compact set of forecasting
families, and selects the candidate with minimum nescience.

The implementation follows the API of mnplib: candidate models are evaluated through
``subset``, ``predictions``, and ``model_string``. The public estimator never asks
a metric object to inspect a fitted model.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, get_args

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator
from sklearn.metrics import r2_score
from sklearn.utils.validation import check_is_fitted

from mnplib.automl import CandidateEvaluator
from mnplib.utils import _FittedStateMixin, _check_feature_matrix
from mnplib.automl.descriptions import describe_candidate_model
from mnplib.automl.configuration import validated_search_options
from mnplib.automl.results import candidate_results_dataframe

from .._diagnostics import warn_unreliable_estimate
from .._types import XType
from ..nescience import Nescience
from .analysis import TimeSeriesAnalysis
from .lagged import LaggedRepresentationBuilder, WindowSize
from .searchers import (
    ARIMASearcher,
    AutoregressiveSearcher,
    ExponentialSmoothingSearcher,
    MovingAverageSearcher,
    StateSpaceSearcher,
    TimeSeriesSearchContext,
)
from .selection import (
    TimeSeriesCandidateResult,
)


ModelName = Literal[
    "autoregressive",
    "moving_average",
    "exponential_smoothing",
    "arima",
    "state_space",
]


class TimeSeries(_FittedStateMixin, BaseEstimator):
    """
    Forecast a numeric time series using nescience-based model selection.

    The class converts a sequence into a lagged supervised representation and
    evaluates forecasting candidates on the full representation. No train/test or
    holdout split is introduced.

    Parameters
    ----------
    X_type : {"auto", "numeric", "categorical"}, default="numeric"
        Feature encoding used by miscoding. Lagged time-series features are
        numeric by construction; ``"numeric"`` is the recommended setting.

    window_size : int or "auto", default="auto"
        Number of past observations used to build lagged features. If
        ``"auto"``, the window size is ``floor(sqrt(n_samples))`` with a lower
        bound of one.

    models : sequence of {"autoregressive", "moving_average", "exponential_smoothing", "arima", "state_space"}, optional
        Defaults to autoregression, moving averages and exponential smoothing.
        Include "arima" or "state_space" to fit nonseasonal ARIMA models or
        structural levels and trends using the target history only.

    search_options : mapping, optional
        Per-family search settings. Autoregressive accepts ``min_improvement``;
        moving_average accepts ``windows``; exponential_smoothing accepts
        ``windows`` and ``alphas``. ARIMA accepts ``orders`` as (p, d, q) triples
        and tests d in {0, 1} and p + q <= 2 by default. State space accepts
        ``models`` as a sequence of "local_level", "smooth_trend" and
        "local_linear_trend", defaulting to all three. Both native families
        accept ``max_iter``, defaulting to 50 optimizer iterations per candidate.

    weight : float, default=0.5
        Miscoding's RMS coefficient in [0, 1]. Mismodel receives 1 - weight.

    random_state : int or None, default=None
        Stored for estimator reproducibility and future candidate families.

    Attributes
    ----------
    fitted_values_ : ndarray of shape (n_samples,)
        Training predictions aligned with the supplied series. Initial positions
        lacking a complete lag window contain NaN. Forecasts are produced by
        ``forecast()``; ``score()`` evaluates subsequent observed values.
    """

    _VALID_X_TYPES = get_args(XType)
    _VALID_MODELS = get_args(ModelName)

    def __init__(
        self,
        *,
        X_type: XType = "numeric",
        window_size: WindowSize = "auto",
        models: Sequence[ModelName] | None = None,
        search_options: Mapping[str, Mapping[str, object]] | None = None,
        weight: float = 0.5,
        random_state: int | None = None,
        verbose: int = 0,
    ):
        self.X_type = X_type
        self.window_size = window_size
        self.models = models
        self.search_options = search_options
        self.weight = weight
        self.random_state = random_state
        self.verbose = verbose

    def fit(self, y, X=None):
        """Fit forecasting candidates and select the one with minimum nescience."""
        self._reset_fit()
        self._validate_configuration()

        builder = LaggedRepresentationBuilder(window_size=self.window_size)
        representation, X_exogenous, exogenous_names = builder.build(y, X)

        self.y_ = builder.validate_y(y).copy()
        self.X_exogenous_ = None if X_exogenous is None else X_exogenous.copy()
        self._exogenous_columns_ = X.columns.copy() if isinstance(X, pd.DataFrame) else None
        self.exogenous_feature_names_ = exogenous_names
        self.window_size_ = builder.resolve_window_size(len(self.y_))
        self.X_supervised_ = representation.X
        self.y_supervised_ = self.y_[self.window_size_:]
        self.feature_names_in_ = np.asarray(representation.feature_names, dtype=object)
        self.feature_metadata_ = tuple(representation.feature_metadata)

        self.nescience_ = self._make_aggregator().fit(self.X_supervised_, self.y_supervised_)
        self.nescience_.feature_names_in_ = self.feature_names_in_.copy()
        self.miscoding_ = self.nescience_.miscoding_
        self.mismodel_ = self.nescience_.mismodel_

        self.evaluator_ = CandidateEvaluator(
            X=self.X_supervised_,
            y=self.y_supervised_,
            nescience=self.nescience_,
            feature_names=list(self.feature_names_in_),
        )
        self.results_ = []
        self.diagnostics_ = []
        self.searchers_ = self._resolve_searchers()
        self._fit_searchers()

        results = list(self.results_)
        valid_results = [
            result
            for result in results
            if np.isfinite(result.nescience)
        ]
        if not valid_results:
            if any(item.get("reason") == "constant_lag" for item in self.diagnostics_):
                raise ValueError("No eligible forecast candidate: the requested windows contain constant lags.")
            if self.diagnostics_:
                reasons = sorted({item["reason"] for item in self.diagnostics_})
                raise ValueError("No eligible forecast candidate: "
                                 + ", ".join(reasons) + ". See diagnostics_.")
            raise ValueError(
                "No time-series candidate with finite nescience could be evaluated."
            )

        results.sort(key=self._candidate_sort_key)

        self.candidate_results_ = results
        self.results_ = candidate_results_dataframe(results, self.feature_names_in_)
        self._set_selected_result(results[0])

        if self.verbose:
            for result in results:
                print(
                    f"{result.name}: nescience={result.nescience:.6f}, "
                    f"estimator_score={result.estimator_score:.6f}"
                )

        self.is_fitted_ = True
        warn_unreliable_estimate("TimeSeries.fit", self.best_result_.subset_diagnostics)
        return self


    @classmethod
    def family_capabilities(cls) -> dict[str, dict[str, object]]:
        """Return independent capability records keyed by supported family ID.

        Structural models and ARIMA orders with moving-average errors use the
        nonconstant target window as a diagnostic proxy. Other orders report actual lags.
        """
        return {
            family: {
                "supports_exogenous": family == "autoregressive",
                "uses_future_exogenous": family == "autoregressive",
                "subset_semantics": "diagnostic_proxy" if family in {"arima", "state_space"} else "lag_inputs",
                "forecast_strategy": "native" if family in {"arima", "state_space"} else "recursive",
                "executable_description": True,
            }
            for family in cls._VALID_MODELS
        }

    def _candidate_result(self, candidate: str | None):
        check_is_fitted(self)
        if candidate is None:
            return self.best_result_
        for result in self.candidate_results_:
            if result.name == candidate:
                return result
        raise ValueError(f"Unknown time-series candidate {candidate!r}.")

    def fitted_values(self, candidate: str | None = None) -> np.ndarray:
        """Return aligned training predictions, with NaN before the lag window.

        Choosing a candidate does not change the minimum-nescience model.
        The returned array is independent of the stored fitted artifacts.
        """
        result = self._candidate_result(candidate)
        values = np.full(len(self.y_), np.nan, dtype=float)
        values[self.window_size_:] = result.artifacts.predictions
        return values

    def forecast(self, steps: int = 1, *, X_future=None, candidate: str | None = None) -> np.ndarray:
        """Forecast with a named candidate, or the best model when omitted.

        Candidate selection does not mutate the minimum-nescience model.
        """
        check_is_fitted(self)
        if isinstance(steps, (bool, np.bool_)) or not isinstance(steps, (int, np.integer)) or steps < 1:
            raise ValueError("steps must be a positive integer.")

        result = self._candidate_result(candidate)
        if self.family_capabilities()[result.family]["forecast_strategy"] == "native":
            return result.model.forecast(steps=steps, X_future=X_future)

        y_history = list(np.asarray(self.y_, dtype=float))
        X_history, X_future_array = self._prepare_future_exogenous(steps, X_future)
        selected = list(result.artifacts.description.feature_indices)
        forecasts: list[float] = []

        for step in range(steps):
            row = LaggedRepresentationBuilder.single_forecast_row(
                y_history=np.asarray(y_history, dtype=float),
                X_history=None if X_history is None else np.asarray(X_history, dtype=float),
                window_size=self.window_size_,
            )
            forecast_value = float(result.model.predict(row[:, selected])[0])
            forecasts.append(forecast_value)
            y_history.append(forecast_value)

            if X_history is not None:
                X_history.append(np.asarray(X_future_array[step], dtype=float))

        return np.asarray(forecasts, dtype=float)

    def score(self, y_future, *, X_future=None) -> float:
        """Return forecast R-squared for observations immediately after training."""
        check_is_fitted(self)
        values = np.asarray(y_future, dtype=float)
        if values.ndim != 1 or len(values) < 2 or not np.all(np.isfinite(values)):
            raise ValueError("y_future must contain at least two finite observations.")
        return float(r2_score(values, self.forecast(len(values), X_future=X_future)))


    def nescience(self) -> float:
        """Return the selected candidate's nescience value."""
        check_is_fitted(self)
        warn_unreliable_estimate("TimeSeries.nescience", self.best_result_.subset_diagnostics)
        return float(self.best_result_.nescience)

    def components(self) -> dict[str, float]:
        """Return the four nescience components of the selected candidate."""
        check_is_fitted(self)
        return dict(self.best_result_.components)


    def model_description(
        self,
        candidate: str | None = None,
    ) -> dict[str, object]:
        """Return model-description diagnostics for an evaluated candidate."""
        check_is_fitted(self)
        return describe_candidate_model(
            self.candidate_results_,
            candidate,
            best_result=self.best_result_,
            surfeit=self.mismodel_.surfeit_,
        )

    def results_dataframe(self) -> pd.DataFrame:
        """Return a copy of the candidate comparison table."""
        check_is_fitted(self)
        return self.results_.copy()

    def analysis(self) -> dict[str, object]:
        """Return a numerical analysis of the selected forecasting model.

        The native estimator score is R-squared recorded on the lagged training
        representation. It is not future-forecast performance; use ``score()``
        with subsequent observations to evaluate forecasts.
        """
        check_is_fitted(self)
        explanation = self.nescience_.analysis(**self.best_artifacts_.to_nescience_kwargs())
        explanation.update({
            "candidate": self.model_name_,
            "family": self.best_result_.family,
            "model_type": self.best_artifacts_.model_type,
            "hyperparameters": dict(self.best_result_.hyperparameters),
            "task": "forecasting",
            "native_estimator_score": float(self.best_result_.estimator_score),
            "evaluation_context": "lagged_training",
            "window_size": self.window_size_,
            "selected_lags": self.selected_lags_,
            "selected_features": self.selected_feature_indices_,
            "selected_feature_names": self.selected_feature_names_,
            "n_selected_features": self.best_result_.n_selected_features,
        })
        explanation["metadata"] = {key: value for key, value in self.best_result_.metadata.items()
                                   if key not in explanation and key != "model_name"}
        return explanation

    def lag_analysis(self, *, max_lag: int | None = None) -> pd.DataFrame:
        """Return aligned target and exogenous lag diagnostics.

        max_lag defaults to the fitted window size and must be smaller than the
        series length. All rows use the same target positions. For analysis
        without forecasting, fit TimeSeriesAnalysis directly.
        """
        check_is_fitted(self)
        X = None if self.X_exogenous_ is None else pd.DataFrame(
            self.X_exogenous_, columns=self.exogenous_feature_names_
        )
        return TimeSeriesAnalysis(
            max_lag=self.window_size_ if max_lag is None else max_lag,
            X_type=self.X_type,
        ).fit(self.y_, X).lag_analysis()

    #
    # Searcher orchestration
    #

    def _resolve_searchers(self):
        """Build searchers in the configured model-family order."""
        return [self._make_searcher(name) for name in self._resolved_model_names()]

    def _make_searcher(self, name: str):
        """Instantiate one time-series model-family searcher."""
        if name == "autoregressive":
            return AutoregressiveSearcher()
        if name == "moving_average":
            return MovingAverageSearcher()
        if name == "exponential_smoothing":
            return ExponentialSmoothingSearcher()
        if name == "arima":
            return ARIMASearcher(**self._search_options_["arima"])
        if name == "state_space":
            return StateSpaceSearcher(**self._search_options_["state_space"])
        raise RuntimeError(f"Validated unsupported model family {name!r}.")

    def _fit_searchers(self) -> None:
        """Execute configured searchers and collect shared candidate results."""
        model_names = set(self._resolved_model_names())
        context = TimeSeriesSearchContext(
            X=self.X_supervised_,
            y=self.y_supervised_,
            series=self.y_,
            feature_names=tuple(str(name) for name in self.feature_names_in_),
            evaluator=self.evaluator_,
            window_size=self.window_size_,
            moving_average_windows=(
                tuple(self._moving_average_windows())
                if model_names & {"moving_average", "exponential_smoothing"}
                else tuple()
            ),
            smoothing_alphas=(
                tuple(self._smoothing_alphas())
                if "exponential_smoothing" in model_names
                else tuple()
            ),
            min_improvement=float(self._search_options_["autoregressive"].get("min_improvement", 0.0)),
            smoothing_windows=tuple(self._moving_average_windows("exponential_smoothing")),
        )

        for searcher in self.searchers_:
            report = searcher.search(context)
            for result in report.results:
                capabilities = self.family_capabilities()[result.family]
                result.metadata.setdefault("subset_semantics", capabilities["subset_semantics"])
            self.results_.extend(report.results)
            self.diagnostics_.extend(report.diagnostics)

    #
    # Metric factories
    #

    def _make_aggregator(self) -> Nescience:
        """Return the metric coordinator for the lagged evaluation data."""
        return Nescience(
            X_type=self.X_type,
            y_type="numeric",
            weight=self.weight,
        )

    #
    # Configuration and helpers
    #

    def _resolved_model_names(self) -> tuple[str, ...]:
        if self.models is None:
            return ("autoregressive", "moving_average", "exponential_smoothing")
        return tuple(str(name) for name in self.models)

    def _moving_average_windows(self, family="moving_average") -> list[int]:
        configured = self._search_options_[family].get("windows")
        if configured is None:
            values = range(1, self.window_size_ + 1)
        else:
            values = (int(value) for value in configured)
        windows = sorted({value for value in values if 1 <= value <= self.window_size_})
        if not windows:
            raise ValueError("No valid moving-average windows to evaluate.")
        return windows

    def _smoothing_alphas(self) -> list[float]:
        configured = self._search_options_["exponential_smoothing"].get("alphas")
        if configured is None:
            alphas = [0.1, 0.2, 0.3, 0.5, 0.8]
        else:
            alphas = [float(value) for value in configured]
        if any(alpha <= 0.0 or alpha >= 1.0 for alpha in alphas):
            raise ValueError("All smoothing alphas must lie in the open interval (0, 1).")
        return alphas

    def _prepare_future_exogenous(self, steps: int, X_future):
        if self.X_exogenous_ is None:
            return None, None

        history = [row.copy() for row in np.asarray(self.X_exogenous_, dtype=float)]
        n_exogenous = len(self.exogenous_feature_names_)

        if X_future is None:
            future = np.repeat(np.asarray(history[-1]).reshape(1, -1), steps, axis=0)
        else:
            future = _check_feature_matrix(
                X_future, n_exogenous, self._exogenous_columns_, dtype=float
            )
            if future.shape != (steps, n_exogenous):
                raise ValueError(
                    f"X_future must have shape ({steps}, {n_exogenous}). Got {future.shape}."
                )
        return history, future

    def _selected_lags_from_indices(self, indices) -> list[dict[str, object]]:
        selected_lags = []
        for index in indices:
            metadata = dict(self.feature_metadata_[int(index)])
            metadata["feature_index"] = int(index)
            metadata["feature_name"] = str(self.feature_names_in_[int(index)])
            selected_lags.append(metadata)
        return selected_lags

    def _set_selected_result(self, result: TimeSeriesCandidateResult) -> None:
        self.best_result_ = result
        self.best_artifacts_ = result.artifacts
        self.fitted_values_ = np.full(len(self.y_), np.nan)
        self.fitted_values_[self.window_size_:] = result.artifacts.predictions
        self.model_ = result.model
        self.subset_ = self._subset_mask(result.artifacts.subset)
        self.model_name_ = result.name
        self.best_nescience_ = float(result.nescience)
        self.best_components_ = dict(result.components)
        self.best_model_string_ = str(result.artifacts.model_string)
        self.selected_feature_indices_ = [int(index) for index in result.artifacts.subset]
        self.selected_feature_names_ = [
            str(self.feature_names_in_[index])
            for index in self.selected_feature_indices_
        ]
        self.selected_lags_ = self._selected_lags_from_indices(
            self.selected_feature_indices_
        )

    @staticmethod
    def _candidate_sort_key(result: TimeSeriesCandidateResult) -> tuple[object, ...]:
        if np.isfinite(result.nescience):
            return (0, float(result.nescience), result.n_selected_features, result.name)
        return (1, float("inf"), result.n_selected_features, result.name)

    def _subset_mask(self, selected_indices) -> np.ndarray:
        mask = np.zeros(self.X_supervised_.shape[1], dtype=bool)
        mask[[int(index) for index in selected_indices]] = True
        return mask

    def _validate_configuration(self) -> None:
        self._search_options_ = validated_search_options(self.search_options, {
            "autoregressive": {"min_improvement"},
            "moving_average": {"windows"},
            "exponential_smoothing": {"windows", "alphas"},
            "arima": {"orders", "max_iter"},
            "state_space": {"models", "max_iter"},
        })
        if self.X_type not in self._VALID_X_TYPES:
            raise ValueError(f"Valid options for X_type are {self._VALID_X_TYPES}. Got {self.X_type!r}.")
        if self.models is not None:
            if isinstance(self.models, str) or len(self.models) == 0:
                raise ValueError("models must be a non-empty sequence of model-family names.")
            unknown = set(map(str, self.models)) - set(self._VALID_MODELS)
            if unknown:
                raise ValueError(f"Unknown model names {sorted(unknown)}.")
        arima_orders = self._search_options_["arima"].get("orders")
        if arima_orders is not None:
            try:
                orders = [tuple(order) for order in arima_orders]
            except TypeError as exc:
                raise ValueError("Each ARIMA order must be a three-integer tuple.") from exc
            if not orders:
                raise ValueError("At least one ARIMA order must be configured.")
            for order in orders:
                if len(order) != 3:
                    raise ValueError("Each ARIMA order must be a three-integer tuple.")
                if any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) for value in order):
                    raise ValueError("ARIMA order values must be integers.")
                if any(value < 0 for value in order):
                    raise ValueError("ARIMA order values must be non-negative.")
            self._search_options_["arima"]["orders"] = tuple(
                dict.fromkeys(tuple(map(int, order)) for order in orders)
            )
        state_space_models = self._search_options_["state_space"].get("models")
        if state_space_models is not None:
            if isinstance(state_space_models, str) or not isinstance(state_space_models, Sequence):
                raise ValueError("Expected a sequence of state-space model names.")
            if not state_space_models:
                raise ValueError("At least one state-space model must be configured.")
            structures = tuple(dict.fromkeys(map(str, state_space_models)))
            unknown_state_models = set(structures) - set(StateSpaceSearcher.structures)
            if unknown_state_models:
                raise ValueError(
                    f"Unknown state-space model names {sorted(unknown_state_models)}."
                )
            self._search_options_["state_space"]["models"] = structures
        for family in ("arima", "state_space"):
            iterations = self._search_options_[family].get("max_iter", 50)
            if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 1:
                raise ValueError(f"{family} max_iter must be a positive integer.")
        improvement = self._search_options_["autoregressive"].get("min_improvement", 0.0)
        if not np.isfinite(improvement) or improvement < 0:
            raise ValueError("min_improvement must be finite and non-negative.")
