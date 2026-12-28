"""
Minimum-nescience classifier with selectable internal model families.

``NescienceClassifier`` constructs classifiers through a fixed set of
nescience-guided model-family searchers. Users may restrict which supported
families are evaluated, but arbitrary external estimators are not accepted
by this core estimator.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import check_X_y
from sklearn.utils.validation import check_is_fitted

from ._diagnostics import warn_unreliable_estimate
from ._types import XType
from .automl import CandidateEvaluator, CandidateResult
from .automl.descriptions import describe_candidate_model
from .automl.configuration import validated_search_options
from .automl.results import best_candidate, candidate_results_dataframe
from .automl.wrappers import export_sklearn_model
from .automl.searchers import (
    DecisionTreePruningSearcher,
    LogisticRegressionPrefixSearcher,
    NaiveBayesSearcher,
    LinearSVCSearcher,
    PolynomialSVCSearcher,
    MLPClassifierSearch,
    SearchContext,
)
from .nescience import Nescience
from .utils import _FittedStateMixin, _check_feature_matrix, _resolve_feature_names

SUPPORTED_MODELS = (
    "decision_tree",
    "logistic_regression",
    "linear_svc",
    "polynomial_svc",
    "naive_bayes",
    "mlp",
)

class NescienceClassifier(ClassifierMixin, _FittedStateMixin, BaseEstimator):
    """
    Construct and select classifiers by the minimum-nescience principle.

    Parameters
    ----------
    models : sequence of str or None, default=None
        Supported internal model families to evaluate. If ``None``, all
        families supported are used. If provided, the order is
        preserved after removing duplicate names. Valid names are
        ``"decision_tree"``, ``"logistic_regression"``, ``"linear_svc"``,
        ``"polynomial_svc"`` (binary classification), ``"naive_bayes"``, and ``"mlp"``.
    X_type : {"auto", "numeric", "categorical"}, default="numeric"
        Type policy used when fitting the nescience components on the input
        representation.
    weight : float, default=0.5
        Miscoding's RMS coefficient in [0, 1]. Mismodel receives 1 - weight.
    feature_ranking_criterion : {"deficiency", "miscoding"}, default="deficiency"
        Criterion used to rank features for model-family prefix search.
    max_feature_prefixes : int or None, default=None
        Maximum number of ranked feature prefixes evaluated by searchers. If
        ``None``, every nonconstant feature can appear in the prefix sequence.
        Polynomial SVC evaluates one standardized prefix up to this limit.
    The canonical model string is fixed by the library because it contributes
    directly to surfeit and therefore to nescience.

    random_state : int, RandomState instance, or None, default=None
        Random state forwarded to stochastic searchers and estimators.
    search_options : mapping, optional
        Options keyed by model family, for example
        ``{"logistic_regression": {"max_iter": 1000}, "mlp": {"max_candidates": 5}}``.
        Unknown families and option names raise ValueError.
    verbose : int, default=0
        If nonzero, print evaluated candidate summaries during fitting.
    """

    def __init__(
        self,
        models               : Sequence[str] | None = None,
        X_type               : XType = "numeric",
        weight               : float = 0.5,
        feature_ranking_criterion : str = "deficiency",
        max_feature_prefixes : int | None = None,
        random_state         = None,
        search_options      : Mapping[str, Mapping[str, object]] | None = None,
        verbose              : int = 0,
    ):
        self.models                     = models
        self.X_type                     = X_type
        self.weight                     = weight
        self.feature_ranking_criterion  = feature_ranking_criterion
        self.max_feature_prefixes       = max_feature_prefixes
        self.random_state               = random_state
        self.search_options             = search_options
        self.verbose                    = verbose

        # Addtional private attributes
        # self.X_
        # self.y_ 
        # self.n_samples_in_
        # self.n_features_in_
        # self.model_names_ 
        # self.feature_names_in_ 
        # self.classes_
        # self.nescience_
        # self.evaluator_    # CandidateEvaluator instance
        # self.results_      # Searcher report.results
        # self.diagnostics_  # Searcher report.diagnostics
        # self.searchers_    # List of selected searchers
        # self.best_result_
        # self.model_
        # self.best_nescience_
        # self.best_components_
        # self.best_artifacts_
        # self.best_candidate_name_
        # self.classes_
        # self.is_fitted_

    def fit(self, X, y):
        """
        Fit selected internal searchers and choose minimum nescience.

        Search excludes constant features and requires at least one varying
        column. Predictions use the original feature layout.

        Parameters
        ----------
        X : array-like or pandas.DataFrame of shape (n_samples, n_features)
            Feature matrix. pandas DataFrames preserve column names and allow
            automatic per-column type inference.

        y : array-like of shape (n_samples,)
            Target vector.

        Returns
        -------
        self : NescienceClassifier
            Fitted estimator.        
        """
        self._reset_fit()
        model_names = self._resolve_model_names()
        X_checked, y_checked = check_X_y(X, y, dtype=None, ensure_2d=True, copy=True)
        self._input_columns_ = X.columns.copy() if isinstance(X, pd.DataFrame) else None
        if self._input_columns_ is not None and not self._input_columns_.is_unique:
            raise ValueError("Training feature names must be unique.")

        self.X_                = X_checked
        self.y_                = y_checked.copy()
        self.n_samples_in_     = X_checked.shape[0]
        self.n_features_in_    = X_checked.shape[1]
        self.model_names_      = tuple(model_names)
        self.feature_names_in_ = np.fromiter(_resolve_feature_names(X), dtype=object)
        self.classes_          = np.unique(y_checked)

        self.nescience_ = Nescience(
            X_type             = self.X_type,
            y_type             = "categorical",
            weight             = self.weight,
        )
        self.nescience_.fit(X, self.y_)

        self.evaluator_ = CandidateEvaluator(
            X                    = self.X_,
            y                    = self.y_,
            nescience            = self.nescience_,
            feature_names        = list(self.feature_names_in_),
        )

        self.results_     = []
        self.diagnostics_ = []
        self.searchers_   = self._resolve_searchers(model_names)
        self._fit_searchers()

        best_result = best_candidate(self.results_, self.diagnostics_)
        self.best_result_         = best_result
        self.model_               = best_result.model
        self.best_nescience_      = float(best_result.nescience)
        self.best_components_     = dict(best_result.components)
        self.best_artifacts_      = best_result.artifacts
        self.best_candidate_name_ = best_result.name

        if hasattr(self.model_, "classes_"):
            self.classes_ = np.asarray(self.model_.classes_)

        self.is_fitted_ = True
        warn_unreliable_estimate("NescienceClassifier.fit", best_result.subset_diagnostics)
        return self

    def predict(self, X):
        """
        Predict classes with the selected minimum-nescience classifier.
        """
        check_is_fitted(self)
        X_checked = _check_feature_matrix(X, self.n_features_in_, self._input_columns_)
        return self.model_.predict(X_checked)

    def predict_proba(self, X):
        """
        Predict class probabilities with the selected classifier.
        """
        check_is_fitted(self)

        if not hasattr(self.model_, "predict_proba"):
            raise AttributeError(
                "The selected classifier does not implement predict_proba()."
            )

        X_checked = _check_feature_matrix(X, self.n_features_in_, self._input_columns_)
        return self.model_.predict_proba(X_checked)

    def score(self, X, y):
        """
        Return the native score of the selected classifier.
        """
        check_is_fitted(self)
        X_checked = _check_feature_matrix(X, self.n_features_in_, self._input_columns_)
        return self.model_.score(X_checked, y)

    def get_model(self, *, as_pipeline: bool = False) -> BaseEstimator:
        """
        Return an independent copy of the selected fitted classifier.

        Parameters
        ----------
        as_pipeline : bool, default=False
            If False, return the scikit-learn estimator itself. Its inputs must
            have the selected columns in training order, with any fitted
            preprocessing already applied. If True, return a fitted
            scikit-learn Pipeline containing column selection, preprocessing,
            and the estimator. The pipeline accepts the full feature matrix
            with columns in their original training order.

        Returns
        -------
        model : sklearn.base.BaseEstimator or sklearn.pipeline.Pipeline
            A fitted copy that can be used without refitting or importing
            mnplib. Changing it does not affect this classifier. Probability
            prediction is available when the selected estimator supports it.
        """
        check_is_fitted(self)
        return export_sklearn_model(
            self.model_, as_pipeline=as_pipeline, columns=self._input_columns_
        )

    def nescience(self) -> float:
        """
        Return the nescience value of the selected classifier.
        """
        check_is_fitted(self)
        warn_unreliable_estimate("NescienceClassifier.nescience", self.best_result_.subset_diagnostics)
        return float(self.best_nescience_)

    def components(self) -> dict[str, float]:
        """
        Return the nescience components of the selected classifier.
        """
        check_is_fitted(self)
        return dict(self.best_components_)

    def analysis(self) -> dict[str, object]:
        """
        Return a numerical nescience analysis for the selected classifier.

        The native estimator score is classification accuracy recorded during
        candidate evaluation on the training data, not a held-out score.
        """
        check_is_fitted(self)

        explanation = self.nescience_.analysis(
            **self.best_artifacts_.to_nescience_kwargs()
        )
        explanation["candidate"] = self.best_candidate_name_
        explanation["model_type"]     = self.best_artifacts_.model_type
        explanation["family"] = self.best_result_.family
        explanation["hyperparameters"] = dict(self.best_result_.hyperparameters)
        explanation["task"] = "classification"
        explanation["native_estimator_score"] = float(self.best_result_.estimator_score)
        explanation["evaluation_context"] = "training"

        return explanation


    def results_dataframe(self) -> pd.DataFrame:
        """
        Return all evaluated candidates sorted by ascending nescience.
        """
        check_is_fitted(self)

        return candidate_results_dataframe(self.results_, self.feature_names_in_)


    def model_description(self, candidate: str | None = None) -> dict[str, object]:
        """
        Return model-description diagnostics for an evaluated candidate.
        """
        check_is_fitted(self)
        return describe_candidate_model(
            self.results_,
            candidate,
            best_result=self.best_result_,
            surfeit=self.nescience_.mismodel_.surfeit_,
        )

    def _resolve_model_names(self) -> list[str]:
        """
        Validate and normalize selected internal model-family names.
        """
        if self.models is None:
            return list(SUPPORTED_MODELS)

        if isinstance(self.models, str):
            raise ValueError(
                "models must be a sequence of supported model-family names, "
                "not a single string. Valid options are: "
                f"{', '.join(SUPPORTED_MODELS)}."
            )

        try:
            requested = list(self.models)
        except TypeError as exc:
            raise ValueError(
                "models must be None or a sequence of supported model-family names."
            ) from exc

        if not requested:
            raise ValueError(
                "At least one NescienceClassifier model family must be selected. "
                f"Valid options are: {', '.join(SUPPORTED_MODELS)}."
            )

        unknown = [name for name in requested if name not in SUPPORTED_MODELS]
        if unknown:
            invalid = ", ".join(repr(name) for name in unknown)
            valid = ", ".join(repr(name) for name in SUPPORTED_MODELS)
            raise ValueError(
                f"Unsupported NescienceClassifier model family: {invalid}. "
                f"Valid options are: {valid}."
            )

        selected: list[str] = []
        seen: set[str] = set()
        for name in requested:
            if name in seen:
                continue
            selected.append(str(name))
            seen.add(str(name))

        return selected

    def _resolve_searchers(self, model_names: Sequence[str] | None = None):
        """
        Build searchers in the selected model-family order.
        """
        names = self._resolve_model_names() if model_names is None else list(model_names)
        self._search_options_ = validated_search_options(self.search_options, {
            "decision_tree": DecisionTreePruningSearcher,
            "logistic_regression": LogisticRegressionPrefixSearcher,
            "linear_svc": LinearSVCSearcher,
            "polynomial_svc": PolynomialSVCSearcher,
            "naive_bayes": NaiveBayesSearcher,
            "mlp": MLPClassifierSearch,
        })
        return [self._make_searcher(name) for name in names]

    def _make_searcher(self, name: str):
        """
        Instantiate the searcher for one supported model-family name.
        """
        options = dict(self._search_options_[name])
        if name not in {"naive_bayes", "polynomial_svc"}:
            options.setdefault("random_state", self.random_state)
        if name == "decision_tree":
            return DecisionTreePruningSearcher(
                DecisionTreeClassifier,
                **options,
            )

        if name == "logistic_regression":
            return LogisticRegressionPrefixSearcher(
                **options,
            )

        if name == "linear_svc":
            return LinearSVCSearcher(
                **options
            )

        if name == "polynomial_svc":
            return PolynomialSVCSearcher(**options)

        if name == "naive_bayes":
            return NaiveBayesSearcher(**options)

        if name == "mlp":
            return MLPClassifierSearch(**options)

        raise RuntimeError(f"Validated unsupported model family {name!r}.")

    def _fit_searchers(self) -> None:
        """
        Execute selected internal searchers and collect their results.
        """
        context = SearchContext(
            X             = self.X_,
            y             = self.y_,
            feature_names = list(self.feature_names_in_),
            evaluator     = self.evaluator_,
            task          = "classification",
            random_state  = self.random_state,
            verbose       = self.verbose,
            feature_ranking_criterion = self.feature_ranking_criterion,
            max_feature_prefixes      = self.max_feature_prefixes,
        )

        for searcher in self.searchers_:
            report = searcher.search(context)
            self.results_.extend(report.results)
            self.diagnostics_.extend(report.diagnostics)
            if self.verbose:
                for result in report.results:
                    self._print_result(result)


    @staticmethod
    def _print_result(result: CandidateResult) -> None:
        """
        Print a compact progress line for one evaluated candidate.
        """
        print(
            f"{result.name}: nescience={result.nescience:.6f}, "
            f"estimator_score={result.estimator_score:.6f}"
        )
