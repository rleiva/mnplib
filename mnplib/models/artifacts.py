"""Evaluation data paired with an immutable canonical model description."""

from dataclasses import dataclass
import numpy as np
from .description import ModelDescription
from .language import Feature, execute
from .language.transform import substitute_features


class DescriptionFidelityError(ValueError):
    """Canonical predictions disagree with the fitted model on evaluation rows."""

    def __init__(self, count):
        self.count = count
        super().__init__(
            f"Canonical predictions exceed the model-description fidelity tolerance "
            f"on {count} observations."
        )


def _fitted_subset(model, feature_indices):
    """Extract effective inputs from fitted prediction parameters, not hints."""
    from ..timeseries.models import FixedLinearForecaster, StatsmodelsForecastModel

    if isinstance(model, StatsmodelsForecastModel):
        local_indices = model.selected_feature_indices_
    elif isinstance(model, FixedLinearForecaster):
        local_indices = np.flatnonzero(model.weights_ != 0)
    else:
        from .sklearn import _find_serializer
        local_indices = _find_serializer(model).subset(model)
    return [feature_indices[index] for index in local_indices]


@dataclass(frozen=True)
class ModelArtifacts:
    """Evaluation inputs kept independent of descriptive model metadata."""

    subset: list[int]
    predictions: np.ndarray
    description: ModelDescription

    @property
    def model_string(self):
        return self.description.canonical

    @property
    def model_type(self):
        return self.description.model_type

    def check_fidelity(self, X, *, classification, local_inputs=False):
        """Verify the final expression, including any fitted preprocessing."""
        ast = self.description.ast
        if local_inputs:
            ast = substitute_features(ast, {
                original: Feature(local)
                for local, original in enumerate(self.description.feature_indices)
            })
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            replay = execute(ast, X)
            if replay.shape != self.predictions.shape:
                raise DescriptionFidelityError(len(self.predictions))
            if classification:
                matches = replay == self.predictions
            else:
                replay = np.asarray(replay, dtype=float)
                matches = np.isfinite(replay) & np.isclose(
                    replay, self.predictions, rtol=0.02, atol=0.03,
                )
        if not np.all(matches):
            raise DescriptionFidelityError(int(np.count_nonzero(~matches)))

    def to_nescience_kwargs(self):
        return {"subset": self.subset, "predictions": self.predictions,
                "model_string": self.model_string}
