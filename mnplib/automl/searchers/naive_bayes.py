"""
Nescience-based feature-prefix search for Gaussian Naive Bayes.
"""

from __future__ import annotations

from sklearn.naive_bayes import GaussianNB

from mnplib.automl.wrappers import SelectedFeaturesEstimator

from ._feature_order import miscoding_feature_order
from .base import ModelFamilySearcher, SearchContext, search_report


class NaiveBayesSearcher(ModelFamilySearcher):
    """
    Evaluate Gaussian Naive Bayes over miscoding-ranked feature prefixes.

    The Naive Bayes family is represented by GaussianNB only. The search is not
    performed over Naive Bayes variants or smoothing grids. Instead, the search
    dimension is the representation itself: increasingly large prefixes of the
    feature order induced by miscoding.

    For a feature order (f_1, ..., f_p), the evaluated candidates are:

        (f_1),
        (f_1, f_2),
        ...
        (f_1, ..., f_p).

    Each candidate is fitted once and then evaluated by nescience through the
    standard artifact workflow.
    """

    family = "naive_bayes"

    def __init__(self, *, var_smoothing: float = 1e-9):
        """
        Initialize the Gaussian Naive Bayes prefix searcher.

        Parameters
        ----------
        var_smoothing:
            Numerical smoothing parameter passed to GaussianNB. This is treated
            as a fixed estimator-stability setting, not as a model-selection
            dimension.
        """
        if float(var_smoothing) < 0.0:
            raise ValueError("var_smoothing must be non-negative.")

        self.var_smoothing = float(var_smoothing)

    def search(self, context: SearchContext):
        """
        Fit and evaluate one GaussianNB candidate for each feature prefix.

        The feature order is obtained from the fitted miscoding component. Each
        candidate is trained on the selected feature matrix, while the public
        result model is wrapped so that it can receive the original full input
        representation.
        """
        order, _ = miscoding_feature_order(
            context.evaluator.nescience.miscoding_,
            context.X.shape[1],
            criterion=context.feature_ranking_criterion,
            max_features=context.max_feature_prefixes,
        )

        order = tuple(int(index) for index in order)

        results = []
        diagnostics = []

        if not order:
            diagnostics.append(
                {
                    "family": self.family,
                    "reason": "empty_feature_order",
                }
            )
            return search_report(self.family, results, diagnostics)

        for n_selected_features in range(1, len(order) + 1):
            selected = tuple(order[:n_selected_features])
            X_selected = context.X[:, selected]

            model = GaussianNB(var_smoothing=self.var_smoothing)

            try:
                model.fit(X_selected, context.y)
            except Exception as exc:
                diagnostics.append(
                    {
                        "family": self.family,
                        "reason": "fit_failed",
                        "n_selected_features": int(n_selected_features),
                        "selected_features": list(selected),
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                    }
                )
                continue

            public_model = SelectedFeaturesEstimator(
                model,
                selected,
                n_features_in=context.X.shape[1],
                feature_names=context.feature_names,
            )

            result = context.evaluator.try_evaluate(
                diagnostics,
                name=self._candidate_name(n_selected_features),
                family=self.family,
                model=model,
                feature_indices=selected,
                result_model=public_model,
                hyperparameters={"var_smoothing": self.var_smoothing},
            )

            if result is None:
                continue
            results.append(result)

        return search_report(self.family, results, diagnostics)

    def _candidate_name(self, n_selected_features: int) -> str:
        """
        Return a stable name for a GaussianNB feature-prefix candidate.
        """
        return f"gaussian_nb_prefix_{int(n_selected_features)}"
