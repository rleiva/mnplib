"""Restricted, vectorized interpretation of canonical model semantics."""

import operator
import numpy as np

from .nodes import (
    ModelNode, Constant, Label, Feature, Negate, Binary, And, Conditional,
    Vector, Element, Index, Sum, Comprehension, Recurrence,
)
from .normalize import normalize
from .parse import parse

_OPERATIONS = {
    "+": operator.add, "-": operator.sub, "*": operator.mul,
    "/": operator.truediv, "**": operator.pow, "<": operator.lt,
    "<=": operator.le, ">": operator.gt, ">=": operator.ge, "==": operator.eq,
}


def _recurrence(node, X):
    """Filter chronological observations and emit the next conditional mean."""
    columns = [lag.index for lag in node.lags.items]
    if max(columns) >= X.shape[1]:
        raise ValueError("Recurrence lag index is out of bounds.")
    if not len(X):
        return np.empty(0)
    lags = np.asarray(X[:, columns], dtype=float)
    if not np.array_equal(lags[1:, 1:], lags[:-1, :-1]):
        raise ValueError("Recurrence inputs must be consecutive, overlapping lag windows.")

    def vector(item):
        return np.array([x.value for x in item.items])

    design = vector(node.design)
    transition = np.array([vector(row) for row in node.transition.items])
    covariance = np.array([vector(row) for row in node.covariance.items])
    if isinstance(node.shock.items[0], Vector):
        loadings = np.array([vector(row) for row in node.shock.items])
        noise = loadings.T @ loadings
    else:
        shock = vector(node.shock)
        noise = np.outer(shock, shock)
    observation_noise = node.observation_variance.value if node.observation_variance is not None else 0.
    state = np.zeros_like(design)
    offset = node.offset.value

    # Warm up on the first window, then assimilate only the newest observation.
    history = np.concatenate((lags[0, :0:-1], lags[:, 0]))
    predictions = np.empty(len(history))
    for i, observation in enumerate(history):
        projected = covariance @ design
        variance = design @ projected + observation_noise
        if not np.isfinite(variance) or variance <= 0:
            raise ValueError("Recurrence innovation variance must be positive and finite.")
        gain = projected / variance
        error = observation - (offset + design @ state)
        state = transition @ (state + gain * error)
        posterior = covariance - np.outer(gain, projected)
        covariance = transition @ posterior @ transition.T + noise
        predictions[i] = offset + design @ state
    return predictions[len(columns) - 1:]


def execute(description, X):
    """Predict from an AST or grammar-validated text using quantized parameters.

    Rows of X are observations; feature indices refer to its original columns.
    Conditional branches are evaluated only on rows that take that branch.
    Recurrences consume consecutive lag windows in chronological order.
    """
    node = parse(description) if isinstance(description, str) else normalize(description)
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError("X must be a two-dimensional feature matrix.")
    if type(node) is Recurrence:
        return _recurrence(node, X)

    def visit(item, rows, indices):
        kind = type(item)
        if kind in (Constant, Label):
            return np.full(len(rows), item.value)
        if kind is Feature:
            if item.index >= X.shape[1]:
                raise ValueError(f"Feature index {item.index} is out of bounds.")
            return X[rows, item.index]
        if kind is Index:
            return np.full(len(rows), indices[item.name], dtype=int)
        if kind is Sum:
            result = 0
            for index in range(item.size):
                result = result + visit(item.expression, rows, {**indices, item.index: index})
            return result
        if kind is Comprehension:
            return np.stack([
                visit(item.expression, rows, {**indices, item.index: index})
                for index in range(item.size)
            ], axis=1)
        if kind is Negate:
            return -visit(item.operand, rows, indices)
        if kind is Binary:
            return _OPERATIONS[item.operator](visit(item.left, rows, indices),
                                              visit(item.right, rows, indices))
        if kind is And:
            result = np.ones(len(rows), dtype=bool)
            for child in item.items:
                condition = np.asarray(visit(child, rows, indices), dtype=bool)
                if condition.ndim != 1:
                    raise ValueError("A condition must provide one value per observation.")
                result = np.logical_and(result, condition)
            return result
        if kind is Vector:
            if not item.items:
                return np.empty((len(rows), 0))
            return np.stack([visit(child, rows, indices) for child in item.items], axis=1)
        if kind is Conditional:
            condition = np.asarray(visit(item.condition, rows, indices), dtype=bool)
            if condition.ndim != 1:
                raise ValueError("A condition must provide one value per observation.")
            yes = visit(item.if_true, rows[condition], indices)
            no = visit(item.if_false, rows[~condition], indices)
            if yes.shape[1:] != no.shape[1:]:
                raise ValueError("Conditional branches must have matching output dimensions.")
            output = np.empty((len(rows), *yes.shape[1:]), dtype=np.result_type(yes, no))
            output[condition], output[~condition] = yes, no
            return output
        if kind is Element:
            index = indices[item.index.name] if type(item.index) is Index else item.index
            # Indexed construction evaluates only the requested element.
            if type(item.vector) is Vector:
                if index >= len(item.vector.items):
                    raise ValueError("Element index is out of bounds.")
                return visit(item.vector.items[index], rows, indices)
            if type(item.vector) is Comprehension:
                if index >= item.vector.size:
                    raise ValueError("Element index is out of bounds.")
                return visit(item.vector.expression, rows, {**indices, item.vector.index: index})
            value = visit(item.vector, rows, indices)
            if value.ndim < 2 or index >= value.shape[1]:
                raise ValueError("Element index is out of bounds.")
            return value[:, index]
        raise TypeError(f"Unsupported model node: {kind.__name__}")

    if not isinstance(node, ModelNode):
        raise TypeError("Expected a model expression.")
    return visit(node, np.arange(X.shape[0]), {})
