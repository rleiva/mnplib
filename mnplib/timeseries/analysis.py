"""Model-free information analysis of aligned target and exogenous lags."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from .._types import XType
from ..miscoding import Miscoding, RankingCriterion
from .lagged import LaggedRepresentationBuilder, WindowSize


class TimeSeriesAnalysis(BaseEstimator):
    """Analyze a numeric series without fitting forecasting models.

    Parameters
    ----------
    max_lag : positive int or "auto", default="auto"
        Largest lag in the shared representation. "auto" uses floor(sqrt(n)).
        Must be smaller than the number of observations. Every analysis uses
        targets at positions max_lag through n-1, including single-lag reports.
    X_type : {"auto", "numeric", "categorical"}, default="numeric"
        Miscoding's feature encoding policy. Target encoding is numeric.

    Notes
    -----
    Inputs must be finite, chronologically ordered, equally spaced observations.
    Optional exogenous rows align with y by position, not by pandas index labels.
    Lag 1 is the preceding observation; contemporaneous inputs are not included.
    Constant lag columns are flagged in lag_analysis() and excluded from
    selection, ranking, and empirical subset calculations.
    Reliability diagnostics describe empirical support, not causal relationships
    or out-of-sample forecasting performance. Sparse estimates remain numerical.
    """

    def __init__(self, *, max_lag: WindowSize = "auto", X_type: XType = "numeric"):
        self.max_lag = max_lag
        self.X_type  = X_type

    def fit(self, y, X=None):
        """Build a shared lagged representation and fit only Miscoding.

        y is a one-dimensional numeric series. X, when supplied, is a numeric
        matrix or DataFrame with one row per observation. DataFrame column names
        identify exogenous variables. No forecasting search or model fit occurs.    
        """

        for name in list(vars(self)):
            if name.endswith("_"):
                delattr(self, name)

        builder = LaggedRepresentationBuilder(window_size=self.max_lag)
        representation, exogenous, names = builder.build(y, X)
        frame = pd.DataFrame(representation.X, columns=representation.feature_names)
        metric = Miscoding(X_type=self.X_type, y_type="numeric").fit(frame, representation.y)
        self.y_ = builder.validate_y(y).copy()
        self.X_exogenous_ = None if exogenous is None else exogenous.copy()
        self.exogenous_feature_names_ = names
        self.max_lag_ = builder.resolve_window_size(len(self.y_))
        self.target_positions_ = np.arange(self.max_lag_, len(self.y_))
        self.X_supervised_ = representation.X
        self.y_supervised_ = representation.y.copy()
        self.feature_names_in_ = np.asarray(representation.feature_names, dtype=object)
        self.feature_metadata_ = representation.feature_metadata
        self.miscoding_ = metric
        self.is_fitted_ = True
        return self

    def __sklearn_is_fitted__(self):
        return getattr(self, "is_fitted_", False)

    def lag_analysis(self) -> pd.DataFrame:
        """Return auto/cross-miscoding in feature order with reliability fields.

        source distinguishes target from exogenous variables; attribute and lag
        identify each input. Filter source='target' for auto-miscoding, or
        source='exogenous' for cross-miscoding. Every row uses the same targets.
        """
        check_is_fitted(self)
        table = self.miscoding_.feature_analysis().sort_values("feature_index", ignore_index=True)
        return self._with_lags(table)

    def subset_analysis(self, subset) -> dict[str, object]:
        """Analyze lags jointly using names, integer feature indices, or a mask.

        Indices refer to lag_analysis()['feature_index'], not lag numbers.
        Boolean masks must match the full lagged dimension. The empty sequence
        analyzes the empty subset. selected_lags supplies structured identities.
        """
        check_is_fitted(self)
        values = np.asarray(subset)
        if values.ndim == 1 and values.size and all(isinstance(value, str) for value in values):
            mapping = {name: index for index, name in enumerate(self.feature_names_in_)}
            unknown = [name for name in values if name not in mapping]
            if unknown:
                raise ValueError(f"Unknown lagged feature names: {unknown}.")
            subset = [mapping[name] for name in values]
        return self._with_selected_lags(self.miscoding_.subset_analysis(subset))

    def select_lags(
        self,
        *,
        max_features: int | None = None,
        min_improvement: float = 0.0,
        return_details: bool = False,
    ):
        """Select jointly informative lags by strict miscoding improvement.

        Return selected feature names, usable directly in subset_analysis().
        return_details=True adds the mask, a lag-labelled path, final subset
        diagnostics, and individual lag diagnostics. Pairwise analysis is lazy
        and requested separately. Warning behavior follows Miscoding.
        """
        check_is_fitted(self)
        result = self.miscoding_.select_features(
            max_features=max_features, min_improvement=min_improvement,
            return_details=return_details, include_pairwise_miscoding=False,
        )
        if not return_details:
            return self.feature_names_in_[result].tolist()
        result["path"] = self._with_lags(result["path"])
        result["features"] = self._with_lags(result["features"])
        result["subset"] = self._with_selected_lags(result["subset"])
        return result

    def rank_lags(
        self,
        *,
        max_features: int | None = None,
        criterion: RankingCriterion = "deficiency",
        return_details: bool = False,
    ):
        """Return lag names in greedy subset order, or lag-labelled details.

        Ranking continues without requiring miscoding improvement. Criteria,
        tie-breaking, reliability reports, and warnings follow Miscoding.
        """
        check_is_fitted(self)
        result = self.miscoding_.rank_features(
            max_features=max_features, criterion=criterion,
            return_details=return_details, include_pairwise_miscoding=False,
        )
        if not return_details:
            return self.feature_names_in_[result].tolist()
        result["path"] = self._with_lags(result["path"])
        result["features"] = self._with_lags(result["features"])
        return result

    def pairwise_miscoding_matrix(self) -> pd.DataFrame:
        """Return pairwise lag miscoding with feature names on both axes.

        This describes pairwise information overlap, not conditional redundancy.
        """
        check_is_fitted(self)
        return self.miscoding_.pairwise_miscoding_matrix()

    def _with_lags(self, table):
        metadata = pd.DataFrame(self.feature_metadata_)
        metadata.index.name = "feature_index"
        return table.merge(metadata.reset_index(), on="feature_index", how="left", validate="one_to_one")

    def _with_selected_lags(self, report):
        return {**report, "selected_lags": [
            {"feature_index": index, "feature_name": str(self.feature_names_in_[index]),
             **self.feature_metadata_[index]}
            for index in report["selected_features"]
        ]}
