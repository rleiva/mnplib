"""
Model-family searchers for nescience-based time-series forecasting.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence
import warnings

import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

from mnplib.automl.evaluator import CandidateEvaluator
from mnplib.automl.searchers.base import ModelFamilySearcher, search_report
from mnplib.models import ModelArtifacts, describe_model
from mnplib.models.language import execute
from mnplib.models.serializers.time_series import time_series_model_artifacts

from .models import (
    FixedLinearForecaster,
    StatsmodelsForecastModel,
    exponential_smoothing_weights,
    moving_average_weights,
)
from .selection import TimeSeriesCandidateResult


@dataclass(frozen=True)
class TimeSeriesSearchContext:
    """
    Shared context supplied to time-series model-family searchers.
    """

    X: np.ndarray
    y: np.ndarray
    series: np.ndarray
    feature_names: tuple[str, ...]
    evaluator: CandidateEvaluator
    window_size: int
    moving_average_windows: tuple[int, ...]
    smoothing_alphas: tuple[float, ...]
    min_improvement: float
    smoothing_windows: tuple[int, ...]


class AutoregressiveSearcher(ModelFamilySearcher):
    """
    Evaluate a linear autoregressive candidate selected by miscoding.
    """

    family = "autoregressive"

    def search(self, context: TimeSeriesSearchContext):
        metric = context.evaluator.nescience.miscoding_
        selection = metric.select_features(
            return_details=True, min_improvement=context.min_improvement,
            include_pairwise_miscoding=False,
        )
        selected = np.flatnonzero(selection["mask"])
        if not selected.size:
            features = selection["features"]
            selected = features.loc[~features["is_constant"], "feature_index"].head(1).to_numpy()

        if selected.size:
            model = LinearRegression()
        else:
            model = FixedLinearForecaster(weights=[], intercept=np.mean(context.y))
        model.fit(context.X[:, selected], context.y)
        model_name = "autoregressive"
        artifacts = time_series_model_artifacts(
            model, context.X[:, selected],
            feature_names=selected_feature_names(context, selected),
            feature_indices=selected,
        )
        result = context.evaluator.evaluate_artifacts(
            name=model_name,
            family=self.family,
            model=model,
            artifacts=artifacts,
            estimator_score=float(model.score(context.X[:, selected], context.y)),
            metadata=candidate_metadata(
                context,
                family=self.family,
                model_name=model_name,
                selected=selected,
                extra={"selection_method": "miscoding"},
            ),
            result_factory=TimeSeriesCandidateResult,
        )
        return search_report(self.family, [result])


class MovingAverageSearcher(ModelFamilySearcher):
    """
    Evaluate fixed-window moving-average candidates.
    """

    family = "moving_average"

    def search(self, context: TimeSeriesSearchContext):
        results, diagnostics = [], []
        windows = _target_windows(context, context.moving_average_windows, self.family, diagnostics)
        for window, selected in windows:
            model_name = f"moving_average_{window}"
            model = _window_model(moving_average_weights(window), selected, context, model_name)
            model.fit(context.X[:, selected], context.y)
            artifacts = time_series_model_artifacts(
                model, context.X[:, selected],
                feature_names=selected_feature_names(context, selected),
                feature_indices=selected,
            )
            results.append(
                context.evaluator.evaluate_artifacts(
                    name=model_name,
                    family=self.family,
                    model=model,
                    artifacts=artifacts,
                    estimator_score=float(model.score(context.X[:, selected], context.y)),
                    hyperparameters={"window": int(window)},
                    metadata=candidate_metadata(
                        context,
                        family=self.family,
                        model_name=model_name,
                        selected=selected,
                    ),
                    result_factory=TimeSeriesCandidateResult,
                )
            )
        return search_report(self.family, results, diagnostics)


class ExponentialSmoothingSearcher(ModelFamilySearcher):
    """
    Evaluate fixed finite-window exponential-smoothing candidates.
    """

    family = "exponential_smoothing"

    def search(self, context: TimeSeriesSearchContext):
        results, diagnostics = [], []
        windows = _target_windows(context, context.smoothing_windows, self.family, diagnostics)
        for window, selected in windows:
            for alpha in context.smoothing_alphas:
                model_name = f"exponential_smoothing_w{window}_a{alpha:g}"
                weights = exponential_smoothing_weights(window, alpha)
                model = _window_model(weights, selected, context, model_name)
                model.fit(context.X[:, selected], context.y)
                artifacts = time_series_model_artifacts(
                    model, context.X[:, selected],
                    feature_names=selected_feature_names(context, selected),
                    feature_indices=selected,
                )
                results.append(
                    context.evaluator.evaluate_artifacts(
                        name=model_name,
                        family=self.family,
                        model=model,
                        artifacts=artifacts,
                        estimator_score=float(model.score(context.X[:, selected], context.y)),
                        hyperparameters={"window": int(window), "alpha": float(alpha)},
                        metadata=candidate_metadata(
                            context,
                            family=self.family,
                            model_name=model_name,
                            selected=selected,
                        ),
                        result_factory=TimeSeriesCandidateResult,
                    )
                )
        return search_report(self.family, results, diagnostics)


class _StatsmodelsSearcher(ModelFamilySearcher):
    """Evaluate native one-step predictions after the shared lag warm-up."""

    def search(self, context: TimeSeriesSearchContext):
        from statsmodels.tools.sm_exceptions import ConvergenceWarning

        results, diagnostics = [], []
        window = context.window_size
        constant = context.evaluator.nescience.miscoding_.constant_features_[:window]
        for name, parameters, reason in self._candidates(context):
            detail = {"family": self.family, "candidate": name, **parameters}
            if reason or len(context.y) < 2:
                diagnostics.append({**detail, "reason": reason or "insufficient_observations"})
                continue
            try:
                with warnings.catch_warnings():
                    # Record optimizer failures per candidate rather than emitting a warning.
                    warnings.filterwarnings("ignore", category=ConvergenceWarning)
                    warnings.filterwarnings("ignore", message="Non-(stationary|invertible) starting .*")
                    fitted = self._fit(context.series, **parameters)
                optimizer = fitted.mle_retvals
                iterations = optimizer.get("iterations")
                if not optimizer.get("converged", False):
                    diagnostics.append({**detail, "reason": "not_converged",
                                        "optimizer_iterations": iterations})
                    continue
                predictions = np.asarray(fitted.fittedvalues[window:], dtype=float)
                if not (np.isfinite(fitted.params).all() and np.isfinite(predictions).all()
                        and np.isfinite(fitted.forecast(1)).all()):
                    diagnostics.append({**detail, "reason": "nonfinite_fit"})
                    continue
            except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
                diagnostics.append({**detail, "reason": "fit_failed", "error": str(exc)})
                continue

            model = StatsmodelsForecastModel(fitted, name=name, constant_lags=constant)
            selected = model.selected_feature_indices_
            if constant[selected].any():
                diagnostics.append({**detail, "reason": "constant_lag"})
                continue
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    description = describe_model(model)
                    replay = execute(description.ast, context.X)
            except (ValueError, ArithmeticError) as exc:
                diagnostics.append({**detail, "reason": "description_failed", "error": str(exc)})
                continue
            matches = np.isclose(replay, predictions, rtol=0.02, atol=0.03)
            if not matches.all():
                diagnostics.append({**detail, "reason": "description_fidelity_failed",
                                    "n_mismatched_predictions": int(np.count_nonzero(~matches))})
                continue

            artifacts = ModelArtifacts(selected.tolist(), predictions, description)
            result = context.evaluator.evaluate_artifacts(
                name=name, family=self.family, model=model, artifacts=artifacts,
                estimator_score=float(r2_score(context.y, predictions)),
                hyperparameters=parameters,
                metadata=candidate_metadata(
                    context, family=self.family, model_name=name, selected=selected,
                    extra={"subset_semantics": "diagnostic_proxy" if model.uses_recurrence else "lag_inputs",
                           "converged": True, "optimizer_iterations": iterations},
                ),
                result_factory=TimeSeriesCandidateResult,
            )
            if np.isfinite(result.nescience):
                results.append(result)
            else:
                diagnostics.append({**detail, "reason": "nonfinite_nescience"})
        return search_report(self.family, results, diagnostics)


class ARIMASearcher(_StatsmodelsSearcher):
    """Compare nonseasonal orders on the same aligned target as lag-based rules."""

    family = "arima"
    default_orders = tuple(
        (p, d, q) for d in (0, 1) for p in range(3) for q in range(3 - p)
    )

    def __init__(self, *, orders=None, max_iter=50):
        self.orders = self.default_orders if orders is None else orders
        self.max_iter = max_iter

    def _candidates(self, context):
        for order in self.orders:
            p, d, q = order
            reason = None
            if d > context.window_size or (not q and p + d > context.window_size):
                reason = "insufficient_lag_window"
            # MA initialization estimates residuals using 2q lags, then needs
            # another q residuals to construct the first complete window.
            elif len(context.series) - d <= max(p + q + 1, 3 * q):
                reason = "insufficient_observations"
            yield f"arima_{p}_{d}_{q}", {"order": order}, reason

    def _fit(self, series, order):
        from statsmodels.tsa.arima.model import ARIMA

        return ARIMA(series, order=order, trend="n" if order[1] else "c").fit(
            method_kwargs={"maxiter": self.max_iter}
        )


class StateSpaceSearcher(_StatsmodelsSearcher):
    """Fit structural levels and trends with independent Gaussian disturbances."""

    family = "state_space"
    structures = ("local_level", "smooth_trend", "local_linear_trend")

    def __init__(self, *, models=None, max_iter=50):
        self.models = self.structures if models is None else models
        self.max_iter = max_iter

    def _candidates(self, context):
        for model in self.models:
            # Leave more observations after diffuse initialization than fitted variances.
            states = 1 if model == "local_level" else 2
            variances = 3 if model == "local_linear_trend" else 2
            reason = "insufficient_observations" if len(context.series) <= states + variances else None
            yield f"state_space_{model}", {"model": model}, reason

    def _fit(self, series, model):
        from statsmodels.tsa.statespace.structural import UnobservedComponents

        estimator = UnobservedComponents(series, level=model.replace("_", " "))
        return estimator.fit(maxiter=self.max_iter, disp=False)


def _target_windows(context, windows, family, diagnostics):
    """Keep contiguous windows intact; a uniform history needs only an intercept."""
    constant = context.evaluator.nescience.miscoding_.constant_features_
    uniform_target = np.all(context.y == context.y[0])
    for window in windows:
        if not constant[:window].any():
            yield window, np.arange(window)
        elif uniform_target and constant[:window].all() and np.all(context.X[0, :window] == context.y[0]):
            yield window, np.empty(0, dtype=int)
        else:
            diagnostics.append({"family": family, "window": window, "reason": "constant_lag"})


def _window_model(weights, selected, context, name):
    if not selected.size:
        return FixedLinearForecaster(weights=[], intercept=context.y[0], name=name)
    return FixedLinearForecaster(weights=weights, name=name)


def selected_feature_names(
    context: TimeSeriesSearchContext,
    selected: Sequence[int],
) -> tuple[str, ...]:
    """
    Return public names for selected lagged features.
    """
    return tuple(str(context.feature_names[int(index)]) for index in selected)


def candidate_metadata(
    context: TimeSeriesSearchContext,
    *,
    family: str,
    model_name: str,
    selected: Sequence[int],
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    """
    Return search provenance kept separate from model-description hints.
    """
    selected = tuple(int(index) for index in selected)
    metadata: dict[str, object] = {
        "family": str(family),
        "model_name": str(model_name),
        "window_size": int(context.window_size),
        "n_selected_features": int(len(selected)),
        "selected_feature_names": selected_feature_names(context, selected),
    }
    if extra:
        metadata.update(extra)
    return metadata
