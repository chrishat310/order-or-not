"""Metric helpers for comparing BO runs."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def first_iteration_within_relative_tolerance(
    best_values: Sequence[float],
    optimum: float,
    tol_pct: float,
) -> int | None:
    """Return the first 1-based iteration reaching within tol_pct of optimum.

    For minimization, this means y_best <= optimum + abs(optimum) * tol_pct.
    If optimum is zero, the absolute tolerance is tol_pct.
    """
    if not best_values:
        return None

    if tol_pct < 0:
        raise ValueError("tol_pct must be non-negative")

    abs_tol = abs(optimum) * tol_pct if optimum != 0 else tol_pct
    threshold = optimum + abs_tol

    for idx, value in enumerate(best_values, start=1):
        if value <= threshold:
            return idx
    return None


def paired_seed_difference_curve(
    left: Sequence[Sequence[float]],
    right: Sequence[Sequence[float]],
) -> tuple[list[int], list[float], list[float]]:
    """Compute the mean paired difference curve across matched seeds.

    Args:
        left: Per-seed best-value trajectories for baseline surrogate.
        right: Per-seed best-value trajectories for comparison surrogate.

    Returns:
        iterations, mean_diff, std_diff where diff = right - left.
    """
    if len(left) != len(right):
        raise ValueError("left and right must contain the same number of seeds")
    if not left:
        return [], [], []

    min_len = min(min(len(a), len(b)) for a, b in zip(left, right))
    diffs = []
    for a, b in zip(left, right):
        diffs.append(np.asarray(b[:min_len], dtype=float) - np.asarray(a[:min_len], dtype=float))

    diff_arr = np.stack(diffs, axis=0)
    iterations = list(range(1, min_len + 1))
    mean_diff = diff_arr.mean(axis=0).tolist()
    std_diff = diff_arr.std(axis=0, ddof=1 if diff_arr.shape[0] > 1 else 0).tolist()
    return iterations, mean_diff, std_diff


def wilcoxon_signed_rank(left_final: Sequence[float], right_final: Sequence[float]) -> dict[str, float]:
    """Compute Wilcoxon signed-rank test for paired final values.

    Returns a dict containing statistic and p_value. If all paired differences are
    zero, returns zeros rather than raising.
    """
    if len(left_final) != len(right_final):
        raise ValueError("left_final and right_final must have the same length")
    if len(left_final) == 0:
        return {"statistic": 0.0, "p_value": 1.0}

    from scipy.stats import wilcoxon

    left_arr = np.asarray(left_final, dtype=float)
    right_arr = np.asarray(right_final, dtype=float)
    diffs = right_arr - left_arr
    if np.allclose(diffs, 0.0):
        return {"statistic": 0.0, "p_value": 1.0}

    stat, p_value = wilcoxon(right_arr, left_arr, zero_method="wilcox", alternative="two-sided")
    return {"statistic": float(stat), "p_value": float(p_value)}