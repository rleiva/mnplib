"""
Empirical code-length utilities for the Minimum Nescience Principle.

This module provides functions for discretizing numerical attributes,
estimating empirical probability distributions, and computing empirical
code lengths, measured in bits, for individual attributes and collections
of jointly observed attributes.

Numerical attributes are discretized using equal-width intervals.
Categorical attributes are encoded according to their distinct observed
values.

The functions are stateless and can be used independently of the
estimators provided by mnplib.

Functions
---------
discretize_vector
    Discretize a numerical attribute into equal-width intervals.
empirical_distribution_vector
    Compute the empirical distribution and code length of an attribute.
empirical_distribution_array
    Compute the joint empirical distribution and code length of
    several attributes.
assess_reliability
    Check the empirical support of an observed distribution.

Classes
-------
EmpiricalSummary
    Summary of an empirical distribution and its code length.

Examples
--------
>>> from mnplib import utils
>>> x = ["red", "blue", "red", "blue"]
>>> result = utils.empirical_distribution_vector(x, numeric=False)
>>> result.code_length
4.0
>>> result.n_singletons, result.mean_occupancy, result.singleton_state_fraction
(0, 2.0, 0.0)
>>> utils.assess_reliability(result)
True
"""

# SPDX-FileCopyrightText: 2026 Rafael A. Garcia Leiva
# SPDX-License-Identifier: Apache-2.0


from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from math import log2
from numbers import Real
from typing import get_args

import numpy as np
import pandas as pd
from sklearn.utils.multiclass import type_of_target
from sklearn.utils.validation import (
    check_array,
    check_consistent_length,
    column_or_1d,
)

from ._types import BinSpec, YType

__all__ = [
    "EmpiricalSummary",
    "discretize_vector",
    "empirical_distribution_vector",
    "empirical_distribution_array",
    "assess_reliability",
]

#
# Implementation notes
#
# All empirical code-length computations follow a common workflow:
#
#   1. Validate the input observations.
#   2. Resolve the discretization policy.
#   3. Encode each attribute as a sequence of integer labels.
#   4. Identify observed joint states and count their occurrences.
#   5. Compute empirical probabilities and ideal code lengths.
#
# Numerical attributes are discretized independently. Attributes
# participating in the same empirical distribution share a common
# bin count but have independently determined interval boundaries.
#
# Categorical values are factorized in order of first appearance.
# Integer labels identify equality classes and have no ordinal meaning.
#
# Only observed joint states are materialized. Constructing the full
# Cartesian product of possible states would introduce an exponential
# memory requirement in the number of attributes.
#
# Consistency between marginal and joint discretizations is the
# responsibility of the calling code. Related computations must use
# the same resolved bin count for shared numerical attributes.
#
# No discretization boundaries, encoded observations, or empirical
# distributions are retained between calls.
#


@dataclass(frozen=True)
class _EmpiricalStatistics:
    """Scalar statistics that can be retained without the distribution arrays."""

    code_length: float
    n_samples: int
    n_states: int
    n_singletons: int

    @classmethod
    def from_counts(
        cls, counts: np.ndarray, *, n_samples: int, code_length: float,
    ) -> _EmpiricalStatistics:
        """Summarize positive counts, one per distinct observed state."""
        return cls(code_length, n_samples, counts.size, int(np.count_nonzero(counts == 1)))

    @property
    def mean_occupancy(self) -> float:
        return self.n_samples / self.n_states

    @property
    def singleton_state_fraction(self) -> float:
        return self.n_singletons / self.n_states

    @property
    def singleton_sample_fraction(self) -> float:
        return self.n_singletons / self.n_samples


@dataclass(frozen=True)
class EmpiricalSummary:
    """
    Empirical distribution over one or more jointly encoded variables.

    Parameters
    ----------
    states : numpy.ndarray of shape (n_states, n_variables)
        Distinct observed rows of integer labels, one column per variable.
    counts : numpy.ndarray of shape (n_states,)
        Positive observation count `n_i` for each state.
    probabilities : numpy.ndarray of shape (n_states,)
        Relative frequencies `n_i / n`.
    code_length : float
        Total empirical code length in bits.
    n_samples : int
        Number of observations `n`.
    n_states : int
        Number of distinct observed states `q`.

    Attributes
    ----------
    n_singletons : int
        Number of states seen exactly once, ``q_1 = sum(counts == 1)``.
    mean_occupancy : float
        Mean observations per observed state, ``n / q``.
    singleton_state_fraction : float
        Fraction of observed states seen once, ``q_1 / q``.
    singleton_sample_fraction : float
        Fraction of samples belonging to states seen once, ``q_1 / n``.

    Notes
    -----
    An observed state is a category, a numeric bin, or a combination of
    such labels that occurs in the sample. Empty bins and other possible
    but unobserved combinations do not contribute to `q`. Changing the
    discretization can merge or separate observations and change the
    support statistics. The summary takes ownership of the three arrays
    and marks them read-only so the cached statistics remain consistent.
    """
    states:        np.ndarray
    counts:        np.ndarray
    probabilities: np.ndarray
    code_length:   float
    n_samples:     int
    n_states:      int

    def __post_init__(self) -> None:
        for values in (self.states, self.counts, self.probabilities):
            values.setflags(write=False)

    @cached_property
    def _statistics(self) -> _EmpiricalStatistics:
        """Scan for singletons once, and only when support statistics are needed."""
        return _EmpiricalStatistics.from_counts(
            self.counts, n_samples=self.n_samples, code_length=self.code_length,
        )

    @property
    def n_singletons(self) -> int:
        """Number of distinct observed states with count one."""
        return self._statistics.n_singletons

    @property
    def mean_occupancy(self) -> float:
        """Number of observations divided by the number of observed states."""
        return self._statistics.mean_occupancy

    @property
    def singleton_state_fraction(self) -> float:
        """Number of singletons divided by the number of observed states."""
        return self._statistics.singleton_state_fraction

    @property
    def singleton_sample_fraction(self) -> float:
        """Number of singletons divided by the number of observations."""
        return self._statistics.singleton_sample_fraction


_MIN_MEAN_OCCUPANCY = 2.0
_MAX_SINGLETON_STATE_FRACTION = 0.5


def _has_sufficient_support(
    mean_occupancy: float,
    singleton_state_fraction: float,
    *,
    min_mean_occupancy: float = _MIN_MEAN_OCCUPANCY,
    max_singleton_state_fraction: float = _MAX_SINGLETON_STATE_FRACTION,
) -> bool:
    """Apply the inclusive support criterion to scalar diagnostics."""
    return bool(
        mean_occupancy >= min_mean_occupancy
        and singleton_state_fraction <= max_singleton_state_fraction
    )


def assess_reliability(
    summary: EmpiricalSummary,
    *,
    min_mean_occupancy: float = _MIN_MEAN_OCCUPANCY,
    max_singleton_state_fraction: float = _MAX_SINGLETON_STATE_FRACTION,
) -> bool:
    """
    Assess the empirical support of a distribution without issuing warnings.

    Parameters
    ----------
    summary : EmpiricalSummary
        Distribution returned by ``empirical_distribution_vector`` or
        ``empirical_distribution_array``.
    min_mean_occupancy : float, default=2.0
        Minimum mean number of observations per observed state.
    max_singleton_state_fraction : float, default=0.5
        Maximum fraction of observed states that occur exactly once.

    Returns
    -------
    bool
        True if mean occupancy is at least the minimum and the singleton
        state fraction is at most the maximum. Both boundaries are inclusive.

    Raises
    ------
    ValueError
        If a threshold is boolean, non-real or non-finite, the minimum is
        negative, or the maximum is outside [0, 1].

    Notes
    -----
    These thresholds are heuristics, not statistical guarantees. Passing
    the check does not guarantee that the empirical code length accurately
    approximates Kolmogorov complexity. Frequency-based codes can miss
    algorithmic regularities even in well-supported distributions.

    Examples
    --------
    >>> summary = empirical_distribution_vector([0, 1, 2, 2, 2, 3, 3, 3], numeric=False)
    >>> summary.mean_occupancy
    2.0
    >>> summary.singleton_state_fraction, summary.singleton_sample_fraction
    (0.5, 0.25)
    >>> assess_reliability(summary)
    True
    >>> assess_reliability(summary, max_singleton_state_fraction=0.4)
    False
    """
    if (not isinstance(min_mean_occupancy, Real)
            or isinstance(min_mean_occupancy, (bool, np.bool_, np.timedelta64))
            or not 0 <= min_mean_occupancy < np.inf):
        raise ValueError("min_mean_occupancy must be a finite, non-negative real number.")
    if (not isinstance(max_singleton_state_fraction, Real)
            or isinstance(max_singleton_state_fraction, (bool, np.bool_, np.timedelta64))
            or not 0 <= max_singleton_state_fraction <= 1):
        raise ValueError("max_singleton_state_fraction must be a finite real number in [0, 1].")
    # NumPy scalar comparisons can downcast the statistic to the threshold's precision.
    if isinstance(min_mean_occupancy, np.generic):
        min_mean_occupancy = min_mean_occupancy.item()
    if isinstance(max_singleton_state_fraction, np.generic):
        max_singleton_state_fraction = max_singleton_state_fraction.item()
    return _has_sufficient_support(
        summary.mean_occupancy, summary.singleton_state_fraction,
        min_mean_occupancy=min_mean_occupancy,
        max_singleton_state_fraction=max_singleton_state_fraction,
    )


#
# Validation and encoding
#

class _FittedStateMixin:
    """Keep partially completed fits unavailable to prediction and reporting."""

    def _reset_fit(self):
        for name in tuple(vars(self)):
            if name.endswith("_") and not name.startswith("__"):
                delattr(self, name)

    def __sklearn_is_fitted__(self):
        return getattr(self, "is_fitted_", False)


def _check_feature_matrix(X, n_features, columns=None, *, dtype=None):
    """Check positional width and, for labeled inputs, the training column order."""
    values = check_array(X, dtype=dtype, ensure_2d=True)
    if values.shape[1] != n_features:
        raise ValueError(f"Expected {n_features} features, got {values.shape[1]}.")
    if columns is not None and isinstance(X, pd.DataFrame):
        if not X.columns.equals(pd.Index(columns)):
            raise ValueError("Feature names and order must match the training columns.")
    return values


def _resolve_feature_names(
    X=None, *, feature_names=None, n_features: int | None = None,
) -> list[object]:
    """Return independent feature labels matching the input dimension.

    Explicit names take precedence over DataFrame columns. Unnamed inputs use
    ``x0``, ``x1``, and so on. Column labels retain their original types.
    Supply ``n_features`` when no feature matrix is available.
    """
    if n_features is not None and (
        isinstance(n_features, (bool, np.bool_))
        or not isinstance(n_features, (int, np.integer))
        or n_features < 0
    ):
        raise ValueError("n_features must be a non-negative integer.")

    if X is not None:
        shape = np.shape(X)
        if len(shape) != 2:
            raise ValueError("X must be a two-dimensional feature matrix.")
        if n_features is not None and n_features != shape[1]:
            raise ValueError("n_features must match the number of columns in X.")
        n_features = shape[1]
    if n_features is None:
        raise ValueError("Provide X or n_features to resolve feature names.")

    if feature_names is None:
        feature_names = getattr(X, "columns", None)
    if feature_names is None:
        return [f"x{i}" for i in range(n_features)]
    if isinstance(feature_names, (str, bytes)) or getattr(feature_names, "ndim", 1) != 1:
        raise ValueError("feature_names must be a one-dimensional sequence of labels.")
    try:
        names = list(feature_names)
    except TypeError as exc:
        raise ValueError("feature_names must be a one-dimensional sequence of labels.") from exc
    if len(names) != n_features:
        raise ValueError(
            f"feature_names must have length {n_features}. Got {len(names)} names instead."
        )
    return names


def _validate_y_type(y_type: YType) -> None:
    """Require a target encoding policy declared by ``YType``."""
    valid_types = get_args(YType)
    if not isinstance(y_type, str) or y_type not in valid_types:
        raise ValueError(
            f"Valid options for 'y_type' are {valid_types}. Got y_type={y_type!r} instead."
        )


def _resolve_y_isnumeric(y, *, y_type: YType = "auto") -> bool:
    """Resolve the encoding policy for a validated one-dimensional target.

    Explicit policies take precedence over inference. Automatic inference
    treats binary and multiclass targets as categorical, including numeric
    class labels, and continuous targets as numeric.
    """
    _validate_y_type(y_type)
    if y_type == "numeric":
        return True
    if y_type == "categorical":
        return False

    target_type = type_of_target(y)
    if target_type in ("binary", "multiclass"):
        return False
    if target_type == "continuous":
        return True
    raise ValueError(
        f"Unsupported target type {target_type!r}. Supported one-dimensional "
        "target types are binary, multiclass, and continuous."
    )


def _validate_vector(values, *, name):
    """Require a non-empty one-dimensional vector without reshaping it."""
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array.")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty.")
    return array


def _as_1d_array(x, name: str) -> np.ndarray:
    """
    Convert an input object to a non-empty one-dimensional NumPy array.

    Parameters
    * x : array-like
          Input values.
    * name : str
          Name used in error messages.

    Returns
    * numpy.ndarray
          One-dimensional NumPy array.

    Raises
    * ValueError
          If the input is not one-dimensional or is empty.
    """
    try:
        values = column_or_1d(x, warn=False)
    except ValueError as exc:
        raise ValueError(f"{name} must be a one-dimensional array.") from exc

    values = np.asarray(values)
    if values.size == 0:
        raise ValueError(f"{name} must not be empty.")
    return values


def _validate_columns(
    columns: Sequence[Iterable],
    numeric: Sequence[bool],
) -> tuple[list[np.ndarray], list[bool], int]:
    """
    Validate jointly observed variables.

    Parameters
    * columns : sequence of iterable
          Observed variables. All variables must be one-dimensional and must have
          the same number of observations.
    * numeric : sequence of bool
          Flags indicating whether each variable should be treated as numeric.

    Returns
    * arrays : list of numpy.ndarray
          Validated one-dimensional arrays.
    * numeric_flags : list of bool
          Normalized numeric flags.
    * n_samples : int
          Common number of observations.

    Raises
    * ValueError
          If no variables are provided, if the number of flags does not match the
          number of variables, or if variables have inconsistent lengths.
    """
    if len(columns) == 0:
        raise ValueError("At least one random variable must be provided.")
    numeric_flags = np.asarray(numeric)
    if numeric_flags.ndim != 1 or numeric_flags.size != len(columns):
        raise ValueError("numeric must contain one boolean per column.")
    if not all(isinstance(flag, (bool, np.bool_)) for flag in numeric_flags):
        raise TypeError("numeric flags must be booleans.")

    arrays = [_as_1d_array(column, name=f"columns[{i}]") for i, column in enumerate(columns)]

    try:
        check_consistent_length(*arrays)
    except ValueError as exc:
        raise ValueError("All random variables must have the same number of samples.") from exc

    return arrays, [bool(flag) for flag in numeric_flags], arrays[0].size


def _numeric_array(x, name: str) -> np.ndarray:
    """
    Validate a numeric vector and return it as finite floats.

    Parameters
    * x : array-like
          Numeric values.
    * name : str
          Name used in error messages.

    Returns
    * numpy.ndarray
          Floating-point vector.

    Raises
    * ValueError
          If the vector contains non-numeric, NaN, or infinite values.
    """
    values = _as_1d_array(x, name=name).reshape(-1, 1)

    try:
        values = check_array(
            values,
            dtype=float,
            ensure_2d=True,
            ensure_all_finite=True,
            input_name=name,
        )
    except TypeError:
        # Compatibility with older scikit-learn versions.
        values = check_array(
            values,
            dtype=float,
            ensure_2d=True,
            force_all_finite=True,
            input_name=name,
        )
    except ValueError as exc:
        raise ValueError(f"{name} must contain only finite numeric values.") from exc

    return values.ravel()


def _categorical_codes(x, name: str) -> np.ndarray:
    """
    Encode a categorical vector as integer symbols.

    Missing categorical values are rejected.

    Encoding follows the order of first appearance. This is sufficient for
    empirical code-length computations, because only equality
    classes and empirical frequencies are used.

    Parameters
    * x : array-like
          Categorical values.
    * name : str
          Name used in error messages.

    Returns
    * numpy.ndarray
          Integer-encoded categorical vector.

    Raises
    * ValueError
          If a missing categorical value is found.
    * TypeError
          If a categorical value is unhashable.
    """
    values = _as_1d_array(x, name=name)

    if pd.isna(values).any():
        raise ValueError(f"{name} contains missing categorical values.")

    try:
        codes, _ = pd.factorize(values, sort=False)
    except TypeError as exc:
        raise TypeError(f"{name} contains unhashable categorical values.") from exc

    return codes.astype(int, copy=False)


def _encode_columns(
    columns: Sequence[Iterable],
    numeric: Sequence[bool],
    n_bins: BinSpec = "auto"
) -> np.ndarray:
    """
    Encode variables as integer columns.

    Parameters
    * columns : sequence of iterable
          Variables to encode jointly. All must be non-empty, one-dimensional,
          and have the same length.
    * numeric : sequence of bool
          Whether each variable is numeric. Numeric variables are discretized;
          categorical variables are factorized into integer codes.
    * n_bins : int, "auto", or "adaptive", default="auto"
          Number of bins for numeric variables. ``"auto"`` uses
          ``max(2, floor(2 * n_samples**(1/3)))``. ``"adaptive"`` uses
          ``max(2, floor(2 * n_samples**(1/3) / log2(d + 1)))``, where ``d``
          counts all supplied variables, including categorical variables.
    Returns
    * numpy.ndarray
          Integer array of shape ``(n_samples, n_variables)``.

    Raises
    * ValueError
          If the inputs are inconsistent, invalid, missing, non-finite, or if the
          bin specification is invalid.
    *  TypeError
          If categorical values cannot be factorized.
    """
    arrays, numeric_flags, n_samples = _validate_columns(columns, numeric)
    bins = _resolve_bins(n_bins, n_samples=n_samples, subset_size=len(arrays))

    encoded = [
        discretize_vector(column, n_bins=bins)
        if is_numeric
        else _categorical_codes(column, name=f"columns[{i}]")
        for i, (column, is_numeric) in enumerate(zip(arrays, numeric_flags))
    ]

    return np.column_stack(encoded)


#
# Numeric discretization
#

def _auto_n_bins(n_samples: int) -> int:
    """Resolve the one-dimensional rule, for which log2(1 + 1) is one."""
    return _adaptive_n_bins(n_samples, subset_size=1)


def _adaptive_n_bins(n_samples: int, subset_size: int) -> int:
    """
    Resolve the adaptive bin count for a supplied dimensional context.
    """
    n_samples = int(n_samples)
    subset_size = int(subset_size)

    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    if subset_size <= 0:
        raise ValueError("subset_size must be positive.")

    divisor = log2(subset_size + 1)
    estimate = 2.0 * np.cbrt(float(n_samples)) / divisor
    if divisor.is_integer():
        # For an integer divisor the floor boundary can be tested exactly:
        # k bins fit if and only if (k * divisor)**3 <= 8 * n_samples.
        bins = round(estimate)
        if (bins * int(divisor)) ** 3 > 8 * n_samples:
            bins -= 1
    else:
        bins = int(estimate)
    return max(2, bins)


def _resolve_bins(n_bins: BinSpec, n_samples: int,
                  *, subset_size: int = 1) -> int:
    """
    Resolve an explicit or automatic bin specification.

    Parameters
    * n_bins : int, "auto", or "adaptive"
          Requested bin specification. Integer counts must be at least two.
    * n_samples : int
          Number of observations.
    * subset_size : int, default=1
          Dimensional context for adaptive binning. Distribution utilities use
          the number of supplied variables; subset diagnostics use the number
          of selected features, excluding the target. The default uses the
          one-dimensional rule. Explicit counts and "auto" ignore this size.

    Returns
    * int
          Resolved number of bins.

    Raises
    * ValueError
          If ``n_samples`` or ``subset_size`` is not positive, or if
          ``n_bins`` is invalid.
    """
    n_samples = int(n_samples)

    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    subset_size = int(subset_size)
    if subset_size <= 0:
        raise ValueError("subset_size must be positive.")

    if isinstance(n_bins, str):
        if n_bins == "auto":
            return _auto_n_bins(n_samples)
        if n_bins == "adaptive":
            return _adaptive_n_bins(n_samples, subset_size)
    elif (not isinstance(n_bins, (bool, np.bool_))
          and isinstance(n_bins, (int, np.integer)) and n_bins >= 2):
        return int(n_bins)
    raise ValueError("n_bins must be an integer >= 2, 'auto', or 'adaptive'.")


def discretize_vector(
    x,
    n_bins: BinSpec = "auto"
) -> np.ndarray:
    """
    Discretize a finite numeric vector using uniform bins.

    This is a stateless one-shot discretization function. Bin edges are learned
    from the input vector and are not returned or stored.

    Parameters
    * x : array-like
          Numeric vector to discretize.
    * n_bins : int, "auto", or "adaptive", default="auto"
          Number of uniform bins. ``"auto"`` uses
          ``max(2, floor(2 * n_samples**(1/3)))``. ``"adaptive"`` is
          equivalent for one-dimensional quantities.

    Returns
    * numpy.ndarray
          Integer bin labels.
    """
    values = _numeric_array(x, name="x")
    bins   = _resolve_bins(n_bins, n_samples=values.size)
    
    if float(np.min(values)) == float(np.max(values)):
        return np.zeros(values.size, dtype=int)

    edges = np.histogram_bin_edges(values, bins=bins)
    return np.digitize(values, edges[1:-1], right=False).astype(int)


#
# Counts and code length
#

def _unique_states_and_counts(encoded: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Return observed joint states and their counts.

    Parameters
    * encoded : numpy.ndarray
          Two-dimensional array of encoded variables.

    Returns
    * states : numpy.ndarray
          Distinct observed states.
    * counts : numpy.ndarray
          Frequency of each observed state.

    Raises
    * ValueError
          If ``encoded`` is not two-dimensional.
    """
    encoded = check_array(encoded, dtype=int, ensure_2d=True)
    states, counts = np.unique(encoded, axis=0, return_counts=True)
    return states, counts.astype(float)


def _validate_counts(counts: Sequence[float]) -> tuple[np.ndarray, float]:
    """
    Validate empirical state counts.

    Parameters
    * counts : sequence of float
          Counts associated with observed states.

    Returns
    * counts_array : numpy.ndarray
          One-dimensional floating-point array containing the validated counts.
    * n_samples : float
          Total number of observations, equal to the sum of ``counts_array``.

    Raises
    * ValueError
          If ``counts`` is empty, is not one-dimensional, contains non-finite values,
          contains negative values, or has a sum less than or equal to zero.
    """

    counts_array = check_array(
        counts,
        dtype=float,
        ensure_2d=False,
        ensure_min_samples=1,
        ensure_all_finite=True,
    )

    if counts_array.ndim != 1:
        raise ValueError("counts must be one-dimensional.")
    if np.any(counts_array < 0):
        raise ValueError("counts must be non-negative.")

    n_samples = float(np.sum(counts_array))
    if n_samples <= 0.0:
        raise ValueError("The sum of counts must be positive.")

    return counts_array, n_samples


def _code_length_from_counts(counts: Sequence[float]) -> float:
    """
    Compute empirical code length from state counts, measured in bits.

    Parameters
    * counts : sequence of float
          State counts.

    Returns
    * float
          Empirical code length.
    """
    counts_array, n_samples = _validate_counts(counts)
    if np.any(counts_array == 0):
        counts_array = counts_array[counts_array > 0]
    return _observed_code_length(counts_array, counts_array / n_samples)


def _observed_code_length(counts: np.ndarray, probabilities: np.ndarray) -> float:
    """Compute the length in bits for observed states with positive probability."""
    return float(np.sum(counts * (-np.log2(probabilities))))


#
# Empirical summaries
#

def _empirical_distribution(
    columns:  Sequence[Iterable],
    numeric:  Sequence[bool],
    n_bins:   BinSpec,
) -> EmpiricalSummary:
    """Encode jointly observed columns and summarize their empirical counts."""
    encoded = _encode_columns(
        columns,
        numeric,
        n_bins=n_bins
    )

    states, counts = _unique_states_and_counts(encoded)
    n_samples      = encoded.shape[0]
    probabilities  = counts / n_samples

    return EmpiricalSummary(
        states        = states,
        counts        = counts,
        probabilities = probabilities,
        code_length   = _observed_code_length(counts, probabilities),
        n_samples     = n_samples,
        n_states      = int(states.shape[0]),
    )


def empirical_distribution_vector(
    x,
    *,
    numeric: bool = True,
    n_bins: BinSpec = "auto",
) -> EmpiricalSummary:
    """
    Estimate the empirical distribution of a one-dimensional vector.

    Parameters
    ----------
    x : array-like of shape (n_samples,)
        Non-empty vector of observed values. A pandas Series is accepted.
    numeric : bool, default=True
        Discretize numeric values when True; encode categories when False.
    n_bins : int, "auto", or "adaptive", default="auto"
        Number of uniform bins for numeric values. Both named policies use
        ``max(2, floor(2 * n_samples**(1/3)))`` for a single variable.
        An explicit integer must be at least two. Categorical values are
        encoded without numerical binning under every policy.

    Returns
    -------
    EmpiricalSummary
        Observed states, counts, probabilities, code length in bits, and
        support statistics. ``states`` has shape ``(n_states, 1)``.

    Raises
    ------
    ValueError
        If x is empty, not one-dimensional, contains missing or invalid
        values, or if the bin specification is invalid.
    TypeError
        If numeric is not a boolean or categorical values are unhashable.

    See Also
    --------
    assess_reliability : Check empirical support using the summary.

    Notes
    -----
    When comparing this marginal with a joint distribution, pass the same
    explicit integer bin count to both functions to keep discretization
    consistent for shared numeric variables.
    """
    if not isinstance(numeric, (bool, np.bool_)):
        raise TypeError("numeric must be a boolean.")
    values = np.asarray(x, dtype=object)
    if values.ndim != 1:
        raise ValueError("x must be a one-dimensional array.")
    return _empirical_distribution([values], [numeric], n_bins)


def empirical_distribution_array(
    X,
    *,
    numeric: bool | Sequence[bool] = True,
    n_bins: BinSpec = "adaptive",
) -> EmpiricalSummary:
    """
    Estimate the empirical joint distribution of a two-dimensional array.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_variables)
        Rows are samples and columns are variables. A pandas DataFrame is
        accepted. Both dimensions must be non-empty.
    numeric : bool or sequence of bool, default=True
        A boolean applies to every column. A sequence specifies one flag per
        column, in column order. Numeric columns are discretized independently;
        categorical columns are encoded by equality of their values.
    n_bins : int, "auto", or "adaptive", default="adaptive"
        Number of uniform bins per numeric column. ``"adaptive"`` uses
        ``max(2, floor(2 * n_samples**(1/3) / log2(n_variables + 1)))``.
        All columns count toward n_variables, including categorical columns.
        ``"auto"`` uses ``max(2, floor(2 * n_samples**(1/3)))`` regardless
        of dimension. An explicit integer must be at least two. Categorical
        columns are encoded without numerical binning under every policy.

    Returns
    -------
    EmpiricalSummary
        Observed joint states, counts, probabilities, code length in bits,
        and support statistics. Only observed combinations are stored;
        ``states`` has shape ``(n_states, n_variables)``.

    Raises
    ------
    ValueError
        If X is empty, not two-dimensional, contains missing or invalid
        values, if numeric has the wrong shape, or if n_bins is invalid.
    TypeError
        If numeric flags are not booleans or categorical values are unhashable.

    See Also
    --------
    assess_reliability : Check empirical support using the summary.

    Notes
    -----
    When comparing marginal and joint code lengths, pass the same explicit
    integer bin count to all related distributions. Resolving adaptive counts
    separately for different numbers of columns produces different
    discretizations of their shared numeric variables.
    """
    values = check_array(X, dtype=object, ensure_2d=True, ensure_all_finite=False)
    columns = [values[:, j] for j in range(values.shape[1])]
    flags = [numeric] * len(columns) if isinstance(numeric, (bool, np.bool_)) else numeric
    return _empirical_distribution(columns, flags, n_bins)
