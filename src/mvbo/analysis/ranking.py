"""Wilcoxon-Holm critical-difference ranking for cross-method BO comparison.

Three ranking criteria (one CD diagram each):

    * **Fixed iteration**: best median objective at a fixed iteration budget.
    * **Fixed objective**: median iterations to reduce the objective by ≥ 95 %
      of the initial-to-optimum gap; methods that fail fall back to final
      objective at the iteration budget.
    * **Fixed time**: best median objective within a time budget defined as the
      median total wall-clock time of the fastest method on each benchmark.

Pipeline for each criterion
    1. Build a ``(n_benchmarks, n_methods)`` score matrix via the corresponding
       ``build_*_scores`` helper (lower is always better).
    2. Rank methods within each benchmark; average ranks across benchmarks.
    3. Pairwise Wilcoxon signed-rank tests + Holm step-down correction.
    4. Extract cliques (maximal groups of non-significantly-different methods).

The result is a :class:`CDResult` ready for plotting.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata, wilcoxon

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RunRecord:
    """One BO run: running-minimum trajectory + cumulative wall-clock."""

    benchmark: str
    method: str
    seed: int
    y_best: np.ndarray    # (n_iters,) monotonically non-increasing
    elapsed_s: np.ndarray # (n_iters,) cumulative seconds; same length as y_best


@dataclass
class CDResult:
    """Output of :func:`wilcoxon_holm_cd`. Drives the CD diagram plot."""

    methods: list[str]
    avg_ranks: np.ndarray          # (n_methods,); lower = better
    score_matrix: np.ndarray       # (n_benchmarks, n_methods); lower = better
    benchmarks: list[str]
    p_values: np.ndarray           # (n_methods, n_methods); symmetric, NaN diag
    holm_significant: np.ndarray   # (n_methods, n_methods) bool
    cliques: list[list[int]]       # method-index groups ordered by avg_rank
    alpha: float
    metric_name: str


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _gather_seeds(
    runs: Sequence[RunRecord],
    benchmark: str,
    method: str,
) -> list[RunRecord]:
    return [r for r in runs if r.benchmark == benchmark and r.method == method]


def _at_iter(arr: np.ndarray, idx: int) -> float:
    """Value at position ``idx``, clamped to the last element."""
    if idx >= arr.shape[0]:
        return float(arr[-1])
    return float(arr[idx])


# ---------------------------------------------------------------------------
# Score builders
# ---------------------------------------------------------------------------

def build_fixed_iteration_scores(
    runs: Sequence[RunRecord],
    methods: list[str],
    benchmarks: list[str],
    iter_idx: int,
) -> np.ndarray:
    """Return a ``(n_benchmarks, n_methods)`` score matrix.

    Score = median ``y_best`` at ``iter_idx`` across seeds.  Lower is better.
    Missing (benchmark, method) combinations are filled with ``np.inf``.
    """
    matrix = np.full((len(benchmarks), len(methods)), np.inf)
    for b_i, bm in enumerate(benchmarks):
        for m_i, method in enumerate(methods):
            seeds = _gather_seeds(runs, bm, method)
            if not seeds:
                logger.warning("No runs: benchmark=%s method=%s", bm, method)
                continue
            vals = [_at_iter(r.y_best, iter_idx) for r in seeds]
            matrix[b_i, m_i] = float(np.median(vals))
    return matrix


def build_fixed_objective_scores(
    runs: Sequence[RunRecord],
    methods: list[str],
    benchmarks: list[str],
    optima: dict[str, float],
    tol_pct: float,
    iter_max: int,
) -> np.ndarray:
    """Return a ``(n_benchmarks, n_methods)`` score matrix.

    For each (benchmark, method, seed) compute the first iteration ``t`` at
    which ``y_best[t] <= target`` where::

        target = tol_pct * y_init + (1 - tol_pct) * optimum

    With ``tol_pct=0.05`` the method must close 95 % of the initial-to-optimum
    gap.  ``y_init = y_best[0]`` (best value in the initial random sample).

    Median iteration-count across seeds.  If the median run never reaches the
    target (median ≥ ``iter_max + 1``), the score is set to::

        (iter_max + 1) + normalised_final_y   ∈ (iter_max+1, iter_max+2)

    ensuring that non-reaching methods always rank *worse* than reaching ones
    but are themselves ordered by their final objective.

    Benchmarks absent from ``optima`` are filled with ``np.nan`` and excluded
    from statistical tests.
    """
    matrix = np.full((len(benchmarks), len(methods)), np.nan)

    for b_i, bm in enumerate(benchmarks):
        if bm not in optima:
            logger.warning(
                "Benchmark %s has no known optimum; skipped for fixed-objective metric.",
                bm,
            )
            continue
        opt = float(optima[bm])

        # First pass: collect per-seed (iter_to_target | None, final_y).
        per_method: list[list[tuple[int | None, float]]] = []
        all_final_y: list[float] = []
        for method in methods:
            seeds = _gather_seeds(runs, bm, method)
            if not seeds:
                per_method.append([])
                continue
            method_data: list[tuple[int | None, float]] = []
            for r in seeds:
                # y_best[0] is a logged nan placeholder (the incumbent is finite
                # only from index 1 — true on unconstrained cells too), so the
                # initial incumbent is the first FINITE entry, not y_best[0].
                # Using y_best[0] makes target=nan, the <= test always False, and
                # silently collapses this metric onto the final-objective fallback.
                finite = r.y_best[np.isfinite(r.y_best)]
                if finite.size == 0:
                    continue  # no finite incumbent ever — skip this seed
                y_init = float(finite[0])
                target = tol_pct * y_init + (1.0 - tol_pct) * opt
                reached: int | None = None
                upper = min(iter_max + 1, r.y_best.shape[0])
                for t in range(upper):
                    if r.y_best[t] <= target:
                        reached = t + 1  # 1-based
                        break
                final_y = _at_iter(r.y_best, iter_max)
                method_data.append((reached, final_y))
                all_final_y.append(final_y)
            per_method.append(method_data)

        y_min = min(all_final_y) if all_final_y else 0.0
        y_max = max(all_final_y) if all_final_y else 1.0
        y_range = (y_max - y_min) or 1.0

        for m_i, method_data in enumerate(per_method):
            if not method_data:
                continue
            iter_numeric = [
                d[0] if d[0] is not None else (iter_max + 1) for d in method_data
            ]
            final_vals = [d[1] for d in method_data]
            med_iter = float(np.median(iter_numeric))
            med_final = float(np.median(final_vals))

            if med_iter <= iter_max:
                matrix[b_i, m_i] = med_iter
            else:
                normalised = (med_final - y_min) / y_range
                matrix[b_i, m_i] = (iter_max + 1) + normalised

    return matrix


def build_fixed_time_scores(
    runs: Sequence[RunRecord],
    methods: list[str],
    benchmarks: list[str],
    iter_max: int,
    min_total_seconds: float = 1.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Return ``(score_matrix, time_budgets)``.

    ``score_matrix`` is ``(n_benchmarks, n_methods)``; lower is better.

    Per benchmark, the time budget equals the median total elapsed time (at
    ``iter_max``) of the *fastest credible* method.  Methods whose median
    total elapsed time is below ``min_total_seconds`` are assumed to be
    mis-logged (e.g., Optuna TPE under our wrapper records ``elapsed_s ≈ 0``
    because per-iteration timing is not propagated) and are excluded from the
    budget calculation.  Their per-iteration scores are still computed against
    that budget — they will simply look very fast since their ``elapsed_s``
    array is dominated by zeros.

    Score for each (benchmark, method) = median ``y_best`` at the last
    iteration index with ``elapsed_s <= budget``.
    """
    matrix = np.full((len(benchmarks), len(methods)), np.inf)
    time_budgets: dict[str, float] = {}

    for b_i, bm in enumerate(benchmarks):
        med_totals: dict[str, float] = {}
        for method in methods:
            seeds = _gather_seeds(runs, bm, method)
            if not seeds:
                continue
            totals = [_at_iter(r.elapsed_s, iter_max) for r in seeds]
            med_totals[method] = float(np.median(totals))

        if not med_totals:
            logger.warning("No runs for benchmark=%s; skipping time metric.", bm)
            continue

        credible = {m: t for m, t in med_totals.items() if t >= min_total_seconds}
        if not credible:
            logger.warning(
                "No method on benchmark=%s reports elapsed_s >= %.2fs; "
                "falling back to raw min (results may be invalid).",
                bm,
                min_total_seconds,
            )
            credible = med_totals
        else:
            dropped = set(med_totals) - set(credible)
            if dropped:
                logger.info(
                    "benchmark=%s: dropping %s from budget calc (elapsed_s < %.2fs)",
                    bm,
                    sorted(dropped),
                    min_total_seconds,
                )

        budget = min(credible.values())
        time_budgets[bm] = budget

        for m_i, method in enumerate(methods):
            seeds = _gather_seeds(runs, bm, method)
            if not seeds:
                continue
            vals = []
            for r in seeds:
                mask = r.elapsed_s <= budget
                if not mask.any():
                    vals.append(float(r.y_best[0]))
                else:
                    last = int(np.where(mask)[0][-1])
                    vals.append(float(r.y_best[last]))
            matrix[b_i, m_i] = float(np.median(vals))

    return matrix, time_budgets


def bootstrap_avg_rank_ci(
    score_matrix: np.ndarray,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Non-parametric bootstrap CI on average-rank per method.

    The benchmark axis (rows) is the unit of resampling: we draw
    ``n_benchmarks`` benchmark indices with replacement, recompute per-method
    ranks on the resampled matrix, average across the resampled benchmarks,
    and repeat ``n_resamples`` times.  Returns the two-sided ``1 - alpha``
    quantiles of the bootstrap distribution.

    Parameters
    ----------
    score_matrix:
        ``(n_benchmarks, n_methods)`` array; lower is better.  ``inf``/``nan``
        entries are excluded from per-row ranking, matching
        :func:`wilcoxon_holm_cd`.
    n_resamples:
        Number of bootstrap resamples (default 1000).  Reproducible via
        ``seed``.
    alpha:
        Two-sided coverage (default 0.05 → 95 % CI).
    seed:
        RNG seed for reproducibility.

    Returns
    -------
    ci_low, ci_high :
        Each shape ``(n_methods,)``.  ``ci_low[i] / ci_high[i]`` are the
        lower / upper bounds on method ``i``'s mean rank.
    """
    sm = np.where(np.isfinite(score_matrix), score_matrix, np.nan)
    n_bm, n_methods = sm.shape
    rng = np.random.default_rng(seed)

    boot = np.full((n_resamples, n_methods), np.nan)
    for b in range(n_resamples):
        idx = rng.integers(0, n_bm, size=n_bm)
        sub = sm[idx]
        rank_sub = np.full_like(sub, np.nan)
        for r_i in range(n_bm):
            row = sub[r_i]
            finite = np.isfinite(row)
            if not finite.any():
                continue
            rank_sub[r_i, finite] = rankdata(row[finite], method="average")
        boot[b] = np.nanmean(rank_sub, axis=0)

    ci_low = np.nanpercentile(boot, 100.0 * (alpha / 2), axis=0)
    ci_high = np.nanpercentile(boot, 100.0 * (1 - alpha / 2), axis=0)
    return ci_low, ci_high


# ---------------------------------------------------------------------------
# Wilcoxon-Holm pipeline
# ---------------------------------------------------------------------------

def _pairwise_wilcoxon_holm(
    score_matrix: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Pairwise Wilcoxon signed-rank tests with Holm step-down correction.

    Only benchmarks where *both* methods have a finite score contribute to each
    pairwise test.

    Returns
    -------
    p_values : (n_methods, n_methods) float, symmetric, NaN diagonal
    holm_significant : (n_methods, n_methods) bool
    """
    n = score_matrix.shape[1]
    p_values = np.full((n, n), np.nan)

    pairs: list[tuple[int, int, float]] = []
    for i in range(n):
        for j in range(i + 1, n):
            mask = np.isfinite(score_matrix[:, i]) & np.isfinite(score_matrix[:, j])
            xi = score_matrix[mask, i]
            xj = score_matrix[mask, j]
            if xi.size < 2:
                pairs.append((i, j, 1.0))
                continue
            diffs = xi - xj
            if np.allclose(diffs, 0.0):
                pairs.append((i, j, 1.0))
                continue
            try:
                _, p = wilcoxon(xi, xj, zero_method="wilcox", alternative="two-sided")
            except Exception:
                p = 1.0
            pairs.append((i, j, float(p)))

    k = len(pairs)
    pairs_sorted = sorted(pairs, key=lambda t: t[2])
    holm_sig = np.zeros((n, n), dtype=bool)
    reject = True
    for rank_k, (i, j, p) in enumerate(pairs_sorted):
        adjusted = p * (k - rank_k)
        if adjusted > alpha:
            reject = False
        if reject:
            holm_sig[i, j] = True
            holm_sig[j, i] = True
        p_values[i, j] = p
        p_values[j, i] = p

    return p_values, holm_sig


def _build_cliques(holm_significant: np.ndarray, order: list[int]) -> list[list[int]]:
    """Return maximal non-significant cliques in rank-sorted order.

    ``order`` lists method indices sorted by ascending avg_rank.  A clique is a
    maximal contiguous run [start..end] in ``order`` such that no pair within
    the run is significantly different.  Cliques of size 1 are omitted (they
    carry no statistical information on the diagram).
    """
    n = len(order)
    cliques: list[list[int]] = []
    for start in range(n):
        for end in range(n - 1, start, -1):
            group = order[start : end + 1]
            all_nonsig = all(
                not holm_significant[group[a], group[b]]
                for a in range(len(group))
                for b in range(a + 1, len(group))
            )
            if all_nonsig:
                if not any(set(group).issubset(set(c)) for c in cliques):
                    cliques.append(group)
                break
    return cliques


def wilcoxon_holm_cd(
    score_matrix: np.ndarray,
    methods: list[str],
    benchmarks: list[str],
    alpha: float = 0.05,
    metric_name: str = "",
) -> CDResult:
    """Build a :class:`CDResult` from a precomputed score matrix.

    Parameters
    ----------
    score_matrix:
        ``(n_benchmarks, n_methods)`` array; lower is better.  ``np.nan``
        or ``np.inf`` entries exclude that benchmark from the ranking row and
        from pairwise tests for that method pair.
    methods:
        Method labels aligned with columns of ``score_matrix``.
    benchmarks:
        Benchmark labels aligned with rows of ``score_matrix``.
    alpha:
        Family-wise error rate for Holm correction (default 0.05).
    metric_name:
        Human-readable label used in plot titles.
    """
    n_bm, n_methods = score_matrix.shape
    if len(methods) != n_methods or len(benchmarks) != n_bm:
        raise ValueError(
            f"score_matrix shape {score_matrix.shape} does not match "
            f"len(methods)={len(methods)} or len(benchmarks)={len(benchmarks)}"
        )

    # Replace inf with nan so nanmean / isfinite work uniformly.
    sm = np.where(np.isfinite(score_matrix), score_matrix, np.nan)

    rank_matrix = np.full_like(sm, np.nan)
    for b_i in range(n_bm):
        row = sm[b_i]
        finite = np.isfinite(row)
        if not finite.any():
            continue
        finite_ranks = rankdata(row[finite], method="average")
        rank_matrix[b_i, finite] = finite_ranks

    avg_ranks = np.nanmean(rank_matrix, axis=0)
    p_values, holm_sig = _pairwise_wilcoxon_holm(sm, alpha)
    sorted_order = list(np.argsort(avg_ranks))
    cliques = _build_cliques(holm_sig, sorted_order)

    return CDResult(
        methods=methods,
        avg_ranks=avg_ranks,
        score_matrix=sm,
        benchmarks=benchmarks,
        p_values=p_values,
        holm_significant=holm_sig,
        cliques=cliques,
        alpha=alpha,
        metric_name=metric_name,
    )


__all__ = [
    "RunRecord",
    "CDResult",
    "build_fixed_iteration_scores",
    "build_fixed_objective_scores",
    "build_fixed_time_scores",
    "bootstrap_avg_rank_ci",
    "wilcoxon_holm_cd",
]
