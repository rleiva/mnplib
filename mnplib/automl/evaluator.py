"""
Reusable candidate evaluator for minimum-nescience AutoML search.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from typing import Any

from mnplib.models import ModelArtifacts, sklearn_model_artifacts
from mnplib.models.artifacts import DescriptionFidelityError
from mnplib.models.language import Constant, Feature, Binary
from mnplib.models.language.transform import substitute_features
from mnplib.mismodel import mismodel

from .results import CandidateResult


@contextmanager
def candidate_diagnostics(diagnostics, **detail):
    """Record a failed candidate without aborting the rest of the search."""
    try:
        yield
    except DescriptionFidelityError as exc:
        diagnostics.append({
            **detail, "reason": "description_fidelity_failed",
            "n_mismatched_predictions": exc.count, "error": str(exc),
        })
    except (ValueError, TypeError, ArithmeticError, RecursionError) as exc:
        diagnostics.append({**detail, "reason": "description_failed", "error": str(exc)})


class CandidateEvaluator:
    """
    Evaluate fitted models through the explicit artifact workflow.
    """

    def __init__(
        self,
        *,
        X,
        y,
        nescience,
        feature_names: Sequence[str],
    ):
        self.X = X
        self.y = y
        self.nescience = nescience
        self.feature_names = [str(name) for name in feature_names]

    def try_evaluate(self, diagnostics, **candidate) -> CandidateResult | None:
        """Evaluate one search candidate and record any description failure."""
        with candidate_diagnostics(
            diagnostics, candidate=candidate["name"], family=candidate["family"],
            **candidate.get("hyperparameters", {}),
        ):
            return self.evaluate(**candidate)
        return None

    def evaluate(
        self,
        *,
        name: str,
        family: str,
        model,
        hyperparameters: Mapping[str, Any] | None = None,
        feature_indices: Sequence[int] | None = None,
        X_adapter=None,
        result_model=None,
        input_transformer=None,
    ) -> CandidateResult:
        """
        Return a structured result for a fitted candidate model.
        """
        if feature_indices is None:
            X_for_adapter = self.X if X_adapter is None else X_adapter
            adapter_feature_names = self.feature_names
            subset_mapping = None
        else:
            feature_indices = tuple(int(index) for index in feature_indices)
            X_for_adapter = (
                (self.X.iloc[:, list(feature_indices)] if hasattr(self.X, "iloc")
                 else self.X[:, feature_indices])
                if X_adapter is None
                else X_adapter
            )
            adapter_feature_names = [
                self.feature_names[index]
                for index in feature_indices
            ]
            subset_mapping = feature_indices

        adapter_artifacts = sklearn_model_artifacts(
            model,
            X_for_adapter,
            feature_names=adapter_feature_names,
            feature_indices=subset_mapping,
        )
        artifacts = adapter_artifacts
        if input_transformer is not None:
            description = artifacts.description
            replacements = {}
            for local, (index, feature_name) in enumerate(zip(
                description.feature_indices, description.feature_names,
            )):
                mean = input_transformer.mean_[local] if input_transformer.with_mean else 0.0
                scale = input_transformer.scale_[local] if input_transformer.with_std else 1.0
                replacements[index] = Binary(
                    "/", Binary("-", Feature(index, feature_name), Constant(float(mean))),
                    Constant(float(scale)),
                )
            description = replace(
                description, ast=substitute_features(description.ast, replacements),
            )
            artifacts = replace(artifacts, description=description)
        public_model = model if result_model is None else result_model

        return self.evaluate_artifacts(
            name=name,
            family=family,
            model=public_model,
            artifacts=artifacts,
            hyperparameters=hyperparameters,
            score_X=X_for_adapter,
        )

    def evaluate_artifacts(
        self,
        *,
        name: str,
        family: str,
        model,
        artifacts: ModelArtifacts,
        hyperparameters: Mapping[str, Any] | None = None,
        estimator_score: float | None = None,
        score_X=None,
        metadata: Mapping[str, Any] | None = None,
        result_factory=None,
    ) -> CandidateResult:
        """
        Return a structured result from explicit model artifacts.
        """
        artifacts.check_fidelity(self.X, classification=hasattr(model, "classes_"))
        subset_diagnostics = self.nescience.miscoding_.subset_analysis(
            artifacts.subset
        )
        components = {
            "deficiency": float(subset_diagnostics["deficiency"]),
            "surplus": float(subset_diagnostics["surplus"]),
            **self.nescience.mismodel_.components(
                predictions=artifacts.predictions,
                model_string=artifacts.model_string,
            ),
        }
        value = self.nescience.aggregate_components(
            miscoding=subset_diagnostics["miscoding"],
            mismodel=mismodel(inaccuracy=components["inaccuracy"], surfeit=components["surfeit"]),
        )
        native_score = (
            float(estimator_score)
            if estimator_score is not None
            else self._native_score(model, self.X if score_X is None else score_X)
        )

        result_kwargs = {
            "name": str(name),
            "family": str(family),
            "model": model,
            "nescience": float(value),
            "components": dict(components),
            "artifacts": artifacts,
            "estimator_score": native_score,
            "n_selected_features": int(len(artifacts.subset)),
            "hyperparameters": dict(hyperparameters or {}),
            "subset_diagnostics": dict(subset_diagnostics),
        }

        if result_factory is None:
            return CandidateResult(**result_kwargs)

        return result_factory(
            **result_kwargs,
            metadata=dict(metadata or {}),
        )

    def _native_score(self, public_model, X_for_adapter) -> float:
        """
        Return the estimator's native score without letting failures stop search.
        """
        try:
            if hasattr(public_model, "selected_features"):
                return float(public_model.score(self.X, self.y))
            return float(public_model.score(X_for_adapter, self.y))
        except Exception:
            return float("nan")
