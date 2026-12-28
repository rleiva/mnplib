"""
Structured results produced by AutoML model-family searchers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Any

import pandas as pd
from mnplib.mismodel import mismodel
from mnplib.miscoding import miscoding


def best_candidate(results, diagnostics):
    """Choose the first finite minimum, reporting rejected fits if none qualify."""
    valid = (result for result in results if isfinite(result.nescience))
    best = min(valid, key=lambda result: result.nescience, default=None)
    if best is None:
        message = "No candidate with finite nescience could be evaluated."
        reasons = sorted({item["reason"] for item in diagnostics if "reason" in item})
        if reasons:
            message += " Search diagnostics: " + ", ".join(reasons) + ". See diagnostics_."
        raise ValueError(message)
    return best


def candidate_result_row(result, feature_names=None):
    """Build the common candidate report with effective feature diagnostics."""
    features = list(result.artifacts.subset)
    metadata = dict(getattr(result, "metadata", {}))
    names = (list(metadata.get("selected_feature_names", [])) if feature_names is None
             else [str(feature_names[index]) for index in features])
    row = {
        "candidate": result.name,
        "family": result.family,
        "model_type": result.artifacts.model_type,
        "hyperparameters": dict(result.hyperparameters),
        "nescience": float(result.nescience),
        **result.components,
        "miscoding": miscoding(deficiency=result.components["deficiency"],
                               surplus=result.components["surplus"]),
        "mismodel": mismodel(inaccuracy=result.components["inaccuracy"],
                             surfeit=result.components["surfeit"]),
        "native_estimator_score": result.estimator_score,
        "selected_features": features,
        "selected_feature_names": names,
        "n_selected_features": len(features),
        "description_length": len(result.artifacts.model_string.encode("utf-8")),
        "is_reliable": result.is_reliable,
    }
    for key in ("failure_reason", "resolved_n_bins", "n_samples", "n_observed_joint_states",
                "mean_joint_occupancy", "n_singleton_joint_states", "singleton_fraction"):
        row[key] = result.subset_diagnostics.get(key)
    extra = {key: value for key, value in metadata.items()
             if key not in row and key not in {"selected_features", "family", "model_name"}}
    if extra:
        row["metadata"] = extra
    return row


def candidate_results_dataframe(results, feature_names=None):
    """Return a stable comparison table ordered by nescience, with NaNs last."""
    return pd.DataFrame([candidate_result_row(result, feature_names) for result in results]).sort_values(
        "nescience", ascending=True, na_position="last",
        kind="stable", ignore_index=True)


@dataclass(frozen=True)
class CandidateResult:
    """
    Result from evaluating one fitted candidate through explicit artifacts.
    """

    name       : str
    family     : str
    model      : object
    nescience  : float
    components : dict[str, float]
    artifacts  : object
    estimator_score : float = float("nan")
    n_selected_features : int | None = None
    hyperparameters : dict[str, Any] = field(default_factory=dict)
    subset_diagnostics : dict[str, Any] = field(default_factory=dict)

    @property
    def is_reliable(self) -> bool:
        """
        Return whether the candidate subset diagnostics are reliable.
        """
        return bool(self.subset_diagnostics.get("is_reliable", True))

    @property
    def estimator(self):
        """
        Convenience alias.
        """
        return self.model

@dataclass(frozen=True)
class SearchReport:
    """
    Results and diagnostics returned by one model-family searcher.
    """

    family      : str
    results     : list[CandidateResult]
    diagnostics : list[dict[str, Any]] = field(default_factory=list)
