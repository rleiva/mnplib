"""Gaussian class scores using precomputed logarithmic constants."""

import numpy as np
from ..._types import ResolvedTask
from sklearn.naive_bayes import GaussianNB
from sklearn.utils.validation import check_is_fitted
from .base import SklearnSerializer, score_conditionals, signed_sum
from ..language import Constant, Label, Binary


class NaiveBayesSerializer(SklearnSerializer):
    name = "naive_bayes"
    supported_types = (GaussianNB,)

    def task(self, model) -> ResolvedTask:
        return "classification"

    def subset(self, model):
        check_is_fitted(model)
        used = (np.ptp(model.theta_, axis=0) != 0) | (np.ptp(model.var_, axis=0) != 0)
        return np.flatnonzero(used).tolist()

    def metadata(self, model):
        return {"distribution": "gaussian", "n_classes": int(len(model.classes_))}

    def serialize(self, model, *, features):
        scores = []
        for index, prior in enumerate(model.class_prior_):
            terms = []
            for column in self.subset(model):
                variance = float(model.var_[index, column])
                if variance <= 0:
                    raise ValueError("Gaussian variances must be positive.")
                terms.append(("+", Constant(float(-0.5 * np.log(2 * np.pi * variance)))))
                residual = Binary("-", features[column], Constant(float(model.theta_[index, column])))
                penalty = Binary("/", Binary("**", residual, Constant(2)), Constant(2 * variance))
                terms.append(("-", penalty))
            scores.append(signed_sum(Constant(float(np.log(prior))), terms))
        return score_conditionals(scores, tuple(Label(value) for value in model.classes_))
