"""Standalone time-series analysis and minimum-nescience forecasting."""

from .analysis import TimeSeriesAnalysis
from .estimator import TimeSeries
from .models import (
    FixedLinearForecaster, StatsmodelsForecastModel,
    exponential_smoothing_weights, moving_average_weights,
)
from .selection import TimeSeriesCandidateResult
from .lagged import LaggedRepresentation, LaggedRepresentationBuilder

__all__ = [
    "TimeSeries", "TimeSeriesAnalysis", "FixedLinearForecaster", "StatsmodelsForecastModel",
    "TimeSeriesCandidateResult", "LaggedRepresentation", "LaggedRepresentationBuilder",
    "exponential_smoothing_weights", "moving_average_weights",
]
