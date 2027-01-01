"""Shared joint-distribution reporting and warnings for empirical estimates."""

import sys
import warnings

from .utils import EmpiricalSummary, _EmpiricalStatistics, _has_sufficient_support


_JOINT_STATE_ATTRIBUTES = {
    "n_observed_joint_states": "n_states",
    "mean_joint_occupancy": "mean_occupancy",
    "n_singleton_joint_states": "n_singletons",
    "singleton_state_fraction": "singleton_state_fraction",
    "singleton_sample_fraction": "singleton_sample_fraction",
}
JOINT_SUPPORT_FIELDS = ("n_samples", *_JOINT_STATE_ATTRIBUTES)
EMPTY_JOINT_STATES = dict.fromkeys(_JOINT_STATE_ATTRIBUTES)


def joint_state_diagnostics(
    statistics: EmpiricalSummary | _EmpiricalStatistics,
) -> dict[str, object]:
    """Derive the complete joint support report from one distribution."""
    support = {key: getattr(statistics, attr) for key, attr in _JOINT_STATE_ATTRIBUTES.items()}
    reliable = _has_sufficient_support(
        support["mean_joint_occupancy"], support["singleton_state_fraction"],
    )
    return {
        "is_reliable": reliable,
        "failure_reason": None if reliable else "joint_distribution_too_sparse",
        "n_samples": statistics.n_samples,
        **support,
    }


def warn_unreliable_estimate(operation, diagnostics):
    """Warn once about an unreliable estimate, pointing to the external caller."""
    reliable = diagnostics.get("is_reliable")
    if reliable is None or reliable:
        return

    details = ", ".join(
        f"{name}={diagnostics[name]:.3g}"
        for name in (*JOINT_SUPPORT_FIELDS, "resolved_n_bins")
        if diagnostics.get(name) is not None
    )
    stacklevel = 2
    frame = sys._getframe(1)
    while frame is not None:
        module = frame.f_globals.get("__name__", "")
        if not module.startswith("mnplib."):
            break
        stacklevel += 1
        frame = frame.f_back
    del frame
    warnings.warn(
        f"{operation}(): the empirical estimate may be unreliable because the "
        f"joint empirical state space is sparsely populated ({details}). "
        "Inspect the analysis report for reliability diagnostics.",
        RuntimeWarning,
        stacklevel=stacklevel,
    )
