"""Unit tests for mvbo.analysis.ranking (Wilcoxon-Holm CD pipeline)."""

from __future__ import annotations

import numpy as np
import pytest

from mvbo.analysis.ranking import (
    CDResult,
    RunRecord,
    _build_cliques,
    _pairwise_wilcoxon_holm,
    build_fixed_iteration_scores,
    build_fixed_objective_scores,
    build_fixed_time_scores,
    wilcoxon_holm_cd,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _run(bm: str, method: str, seed: int, y: list[float],
         e: list[float] | None = None) -> RunRecord:
    y_arr = np.array(y, dtype=float)
    if e is None:
        e = list(range(len(y)))
    return RunRecord(
        benchmark=bm, method=method, seed=seed,
        y_best=y_arr, elapsed_s=np.array(e, dtype=float),
    )


# ---------------------------------------------------------------------------
# build_fixed_iteration_scores
# ---------------------------------------------------------------------------

class TestFixedIterationScores:
    def test_median_across_seeds(self) -> None:
        runs = [
            _run("bm", "a", 0, [2.0, 1.0]),
            _run("bm", "a", 1, [2.0, 3.0]),  # median at iter 1 = 2.0
            _run("bm", "b", 0, [5.0, 4.0]),
            _run("bm", "b", 1, [5.0, 6.0]),  # median at iter 1 = 5.0
        ]
        matrix = build_fixed_iteration_scores(runs, ["a", "b"], ["bm"], iter_idx=1)
        assert matrix.shape == (1, 2)
        assert matrix[0, 0] == pytest.approx(2.0)
        assert matrix[0, 1] == pytest.approx(5.0)

    def test_clamps_to_last_when_short(self) -> None:
        runs = [_run("bm", "a", 0, [3.0])]  # only 1 iter; iter_idx=5 → clamp
        matrix = build_fixed_iteration_scores(runs, ["a"], ["bm"], iter_idx=5)
        assert matrix[0, 0] == pytest.approx(3.0)

    def test_missing_method_gives_inf(self) -> None:
        runs = [_run("bm", "a", 0, [1.0, 0.5])]
        matrix = build_fixed_iteration_scores(runs, ["a", "b"], ["bm"], iter_idx=1)
        assert np.isinf(matrix[0, 1])

    def test_multiple_benchmarks(self) -> None:
        runs = [
            _run("b1", "a", 0, [1.0]),
            _run("b2", "a", 0, [9.0]),
        ]
        matrix = build_fixed_iteration_scores(runs, ["a"], ["b1", "b2"], iter_idx=0)
        assert matrix[0, 0] == pytest.approx(1.0)
        assert matrix[1, 0] == pytest.approx(9.0)


# ---------------------------------------------------------------------------
# build_fixed_objective_scores
# ---------------------------------------------------------------------------

class TestFixedObjectiveScores:
    def _basic_runs(self) -> list[RunRecord]:
        # Method "fast": closes 95 % gap by iter 2 (1-based).
        # Method "slow": never reaches target within iter_max=5.
        # y_init = 10.0, optimum = 0.0 → target = 0.05*10 + 0.95*0 = 0.5
        return [
            _run("bm", "fast", 0, [10.0, 5.0, 0.4, 0.3, 0.2, 0.1]),
            _run("bm", "fast", 1, [10.0, 3.0, 0.4, 0.3, 0.2, 0.1]),
            _run("bm", "slow", 0, [10.0, 8.0, 7.0, 6.0, 5.0, 4.0]),
            _run("bm", "slow", 1, [10.0, 8.0, 7.0, 6.0, 5.0, 4.0]),
        ]

    def test_reaching_method_scores_by_iteration(self) -> None:
        runs = self._basic_runs()
        matrix = build_fixed_objective_scores(
            runs, ["fast"], ["bm"], optima={"bm": 0.0}, tol_pct=0.05, iter_max=5,
        )
        # Both fast seeds reach at t=3 (y[2]=0.4 ≤ 0.5); 1-based → iter 3.
        assert matrix[0, 0] == pytest.approx(3.0)

    def test_non_reaching_method_ranks_worse_than_reaching(self) -> None:
        runs = self._basic_runs()
        matrix = build_fixed_objective_scores(
            runs, ["fast", "slow"], ["bm"], optima={"bm": 0.0}, tol_pct=0.05, iter_max=5,
        )
        # fast reaches → score < iter_max+1; slow doesn't → score > iter_max+1.
        assert matrix[0, 0] < 6.0
        assert matrix[0, 1] > 6.0

    def test_missing_optimum_gives_nan(self) -> None:
        runs = [_run("bm", "a", 0, [1.0, 0.5])]
        matrix = build_fixed_objective_scores(
            runs, ["a"], ["bm"], optima={}, tol_pct=0.05, iter_max=1,
        )
        assert np.isnan(matrix[0, 0])

    def test_trivial_reach_at_init(self) -> None:
        # y_init = 0.0 == optimum → target = 0.0; already reached at t=0 → score=1.
        runs = [_run("bm", "a", 0, [0.0, 0.0])]
        matrix = build_fixed_objective_scores(
            runs, ["a"], ["bm"], optima={"bm": 0.0}, tol_pct=0.05, iter_max=1,
        )
        assert matrix[0, 0] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# build_fixed_time_scores
# ---------------------------------------------------------------------------

class TestFixedTimeScores:
    def test_time_budget_is_fastest_method(self) -> None:
        # "fast" completes 3 iters in 3 s; "slow" takes 9 s.
        # Budget = 3 s (fastest). At t<=3s: fast has y=0.1, slow has y=5.0.
        runs = [
            _run("bm", "fast", 0, [1.0, 0.5, 0.1], e=[1.0, 2.0, 3.0]),
            _run("bm", "slow", 0, [10.0, 5.0, 2.0], e=[3.0, 6.0, 9.0]),
        ]
        matrix, budgets = build_fixed_time_scores(
            runs, ["fast", "slow"], ["bm"], iter_max=2,
        )
        assert budgets["bm"] == pytest.approx(3.0)
        assert matrix[0, 0] == pytest.approx(0.1)   # fast at last iter ≤ 3s → idx 2
        assert matrix[0, 1] == pytest.approx(10.0)  # slow: only t=0 (3s) qualifies

    def test_no_runs_gives_inf(self) -> None:
        runs = [_run("bm", "a", 0, [1.0], e=[1.0])]
        matrix, _ = build_fixed_time_scores(
            runs, ["a", "b"], ["bm"], iter_max=0,
        )
        assert np.isinf(matrix[0, 1])

    def test_multiple_seeds_median(self) -> None:
        # Two seeds for "a"; budget from "a" itself (only method).
        # Seed 0: y=[1.0,0.5], e=[1,2]; seed 1: y=[1.0,0.2], e=[1,2].
        # budget = median(2,2)=2; both seeds use last iter → y=[0.5,0.2] → median=0.35.
        runs = [
            _run("bm", "a", 0, [1.0, 0.5], e=[1.0, 2.0]),
            _run("bm", "a", 1, [1.0, 0.2], e=[1.0, 2.0]),
        ]
        matrix, budgets = build_fixed_time_scores(
            runs, ["a"], ["bm"], iter_max=1,
        )
        assert budgets["bm"] == pytest.approx(2.0)
        assert matrix[0, 0] == pytest.approx(0.35)


# ---------------------------------------------------------------------------
# _pairwise_wilcoxon_holm
# ---------------------------------------------------------------------------

class TestWilcoxonHolm:
    def _score_matrix_clear(self) -> np.ndarray:
        # 10 benchmarks × 2 methods; method 0 always beats method 1.
        # n=5 is insufficient for Wilcoxon two-sided α=0.05 (min p=0.125); n≥8 works.
        rng = np.random.default_rng(42)
        col0 = rng.uniform(0.0, 1.0, 10)
        col1 = col0 + rng.uniform(5.0, 6.0, 10)  # systematically worse
        return np.column_stack([col0, col1])

    def test_clear_winner_is_significant(self) -> None:
        sm = self._score_matrix_clear()
        p_values, holm_sig = _pairwise_wilcoxon_holm(sm, alpha=0.05)
        assert holm_sig[0, 1], "Method 0 should be significantly better"
        assert holm_sig[1, 0], "Matrix is symmetric"

    def test_identical_scores_not_significant(self) -> None:
        sm = np.tile([1.0, 2.0, 3.0, 4.0, 5.0], (2, 1)).T  # both methods equal
        _, holm_sig = _pairwise_wilcoxon_holm(sm, alpha=0.05)
        assert not holm_sig[0, 1]

    def test_p_values_symmetric(self) -> None:
        sm = self._score_matrix_clear()
        p_values, _ = _pairwise_wilcoxon_holm(sm, alpha=0.05)
        assert np.isnan(p_values[0, 0])
        assert p_values[0, 1] == pytest.approx(p_values[1, 0])

    def test_nan_rows_excluded(self) -> None:
        # Row 2 (bm index 2) has nan for method 1; should still produce a result.
        sm = np.array([
            [1.0, 5.0],
            [2.0, 6.0],
            [3.0, np.nan],
            [0.5, 4.0],
            [1.5, 7.0],
        ])
        p_values, _ = _pairwise_wilcoxon_holm(sm, alpha=0.05)
        assert np.isfinite(p_values[0, 1])


# ---------------------------------------------------------------------------
# _build_cliques
# ---------------------------------------------------------------------------

class TestBuildCliques:
    def test_all_nonsig_gives_one_clique(self) -> None:
        n = 4
        holm_sig = np.zeros((n, n), dtype=bool)
        order = [0, 1, 2, 3]
        cliques = _build_cliques(holm_sig, order)
        assert len(cliques) == 1
        assert set(cliques[0]) == {0, 1, 2, 3}

    def test_all_sig_gives_no_cliques(self) -> None:
        n = 3
        holm_sig = np.ones((n, n), dtype=bool)
        np.fill_diagonal(holm_sig, False)
        order = [0, 1, 2]
        cliques = _build_cliques(holm_sig, order)
        assert cliques == []

    def test_middle_clique(self) -> None:
        # Methods [a, b, c, d] sorted by rank. Only b-c are non-sig.
        n = 4
        holm_sig = np.ones((n, n), dtype=bool)
        np.fill_diagonal(holm_sig, False)
        holm_sig[1, 2] = False
        holm_sig[2, 1] = False
        cliques = _build_cliques(holm_sig, [0, 1, 2, 3])
        assert any(set(c) == {1, 2} for c in cliques)


# ---------------------------------------------------------------------------
# wilcoxon_holm_cd (integration)
# ---------------------------------------------------------------------------

class TestWilcoxonHolmCD:
    def _build_records(self) -> tuple[list[RunRecord], list[str], list[str]]:
        """10 benchmarks × 5 seeds × 2 methods. Method 'good' always better.
        Need ≥8 benchmarks so Wilcoxon two-sided achieves α=0.05."""
        methods = ["good", "bad"]
        benchmarks = [f"b{i}" for i in range(10)]
        rng = np.random.default_rng(0)
        runs: list[RunRecord] = []
        for bm in benchmarks:
            for seed in range(5):
                good_y = rng.uniform(0.1, 1.0, 5)
                bad_y = good_y + rng.uniform(2.0, 4.0, 5)
                elapsed = np.cumsum(rng.uniform(0.5, 1.5, 5))
                runs.append(_run(bm, "good", seed, good_y.tolist(),
                                 elapsed.tolist()))
                runs.append(_run(bm, "bad", seed, bad_y.tolist(),
                                 elapsed.tolist()))
        return runs, methods, benchmarks

    def test_good_ranks_first(self) -> None:
        runs, methods, benchmarks = self._build_records()
        matrix = build_fixed_iteration_scores(runs, methods, benchmarks, iter_idx=4)
        result = wilcoxon_holm_cd(matrix, methods, benchmarks, alpha=0.05,
                                  metric_name="test")
        good_idx = methods.index("good")
        bad_idx = methods.index("bad")
        assert result.avg_ranks[good_idx] < result.avg_ranks[bad_idx]

    def test_good_bad_are_significantly_different(self) -> None:
        runs, methods, benchmarks = self._build_records()
        matrix = build_fixed_iteration_scores(runs, methods, benchmarks, iter_idx=4)
        result = wilcoxon_holm_cd(matrix, methods, benchmarks, alpha=0.05,
                                  metric_name="test")
        assert result.holm_significant[0, 1]

    def test_result_shape(self) -> None:
        runs, methods, benchmarks = self._build_records()
        matrix = build_fixed_iteration_scores(runs, methods, benchmarks, iter_idx=4)
        result = wilcoxon_holm_cd(matrix, methods, benchmarks)
        assert isinstance(result, CDResult)
        assert result.avg_ranks.shape == (2,)
        assert result.p_values.shape == (2, 2)
        assert np.isnan(result.p_values[0, 0])
        assert np.isnan(result.p_values[1, 1])

    def test_wrong_shape_raises(self) -> None:
        matrix = np.zeros((3, 2))
        with pytest.raises(ValueError):
            wilcoxon_holm_cd(matrix, ["a", "b", "c"], ["b1", "b2", "b3"])
