"""Tests for the tabpfn_nsga2_mace arm (TabPFN + bar-quantile MACE, maximised
by NSGA-II instead of tabpfn_int_turbo_mace's one-shot 512-Sobol pool).

Fast tests exercise `_nsga2_tr_front` against a deterministic stub surrogate
(no TabPFN forward pass) to pin trust-region-box respect and lattice
snapping. The slow test runs the full baseline end-to-end with a real
TabPFNSurrogate on a tiny mixed space, mirroring the `@pytest.mark.slow`
TabPFN+MCBO smoke tests in test_baselines.py.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mvbo.baselines.tabpfn_mace_baseline import _IntTR, _level_of, _center_of
from mvbo.baselines.tabpfn_nsga2_mace_baseline import (
    TabPFNNSGA2MACEBaseline,
    _nsga2_tr_front,
)


class _FakeCriterion:
    def __init__(self, borders: torch.Tensor) -> None:
        self.borders = borders


class _FakeBarSurrogate:
    """Deterministic stand-in for a fitted TabPFNSurrogate: a fixed
    piecewise-uniform bar predictive, independent of X. Lets
    `_nsga2_tr_front` (and `_bar_quantiles`, which it calls once per
    generation) be unit-tested without a real TabPFN forward pass."""

    def __init__(self, n_bins: int = 20) -> None:
        self._borders = torch.linspace(-3.0, 3.0, n_bins + 1, dtype=torch.float64)
        # Non-uniform logits so EI/PI/UCB actually vary across the batch
        # (a flat predictive would make every candidate tie on the front).
        rng = np.random.default_rng(0)
        self._logits_row = torch.as_tensor(rng.normal(size=n_bins), dtype=torch.float64)

    def predict_distribution(self, X: torch.Tensor):
        m = X.shape[0]
        logits = self._logits_row.unsqueeze(0).repeat(m, 1)
        return {"criterion": _FakeCriterion(self._borders), "logits": logits}


def _mixed_card() -> list[float]:
    """3 continuous + 1 integer(K=5) + 1 categorical(K=3) -- inf = continuous."""
    return [float("inf"), float("inf"), float("inf"), 5.0, 3.0]


# ---------------------------------------------------------------------------
# Fast: `_nsga2_tr_front` respects the trust region and the discrete lattice.
# ---------------------------------------------------------------------------
def test_front_respects_continuous_tr_box_and_discrete_window():
    card = _mixed_card()
    dim = len(card)
    tr = _IntTR(dim, card)
    tr.length = 0.4  # shrink so the TR box is a strict subset of [0, 1]
    center = np.array([0.5, 0.5, 0.5, _center_of(2, 5), _center_of(1, 3)])

    surrogate = _FakeBarSurrogate()
    front = _nsga2_tr_front(
        surrogate=surrogate, center=center, tr=tr, card=card,
        best_f=0.0, kappa=1.0, pop=8, n_gen=2, seed=0,
    )

    assert front is not None
    assert front.ndim == 2 and front.shape[1] == dim
    assert front.shape[0] >= 1

    lo_box, hi_box = tr.cont_box(center)
    for j in range(3):  # continuous dims
        assert np.all(front[:, j] >= lo_box[j] - 1e-9)
        assert np.all(front[:, j] <= hi_box[j] + 1e-9)

    # Integer dim (j=3, K=5): every row must land exactly on a level centre,
    # within the Hamming step-radius window around the incumbent level.
    K = 5
    cur_lev = _level_of(center[3], K)
    r = tr.step_radius(K)
    lo_l, hi_l = max(0, cur_lev - r), min(K - 1, cur_lev + r)
    for v in front[:, 3]:
        lev = round(v * K - 0.5)
        assert abs(v - _center_of(lev, K)) < 1e-9, f"{v} not on the K={K} lattice"
        assert lo_l <= lev <= hi_l, f"level {lev} outside window [{lo_l},{hi_l}]"

    # Categorical dim (j=4, K=3): same on-lattice check (its "window" is the
    # same step-radius construction; categoricals have no ordinal meaning but
    # the code path is identical to the integer case).
    K = 3
    for v in front[:, 4]:
        lev = round(v * K - 0.5)
        assert abs(v - _center_of(lev, K)) < 1e-9, f"{v} not on the K={K} lattice"
        assert 0 <= lev <= K - 1


def test_front_seed_is_reproducible():
    card = _mixed_card()
    dim = len(card)
    tr = _IntTR(dim, card)
    center = np.array([0.5, 0.5, 0.5, _center_of(2, 5), _center_of(1, 3)])
    surrogate = _FakeBarSurrogate()

    kwargs = dict(surrogate=surrogate, center=center, tr=tr, card=card,
                  best_f=0.0, kappa=1.0, pop=8, n_gen=2, seed=123)
    front_a = _nsga2_tr_front(**kwargs)
    front_b = _nsga2_tr_front(**kwargs)
    np.testing.assert_array_equal(front_a, front_b)


# ---------------------------------------------------------------------------
# Registry wiring.
# ---------------------------------------------------------------------------
def test_registered_under_tabpfn_nsga2_mace():
    from mvbo.baselines import BASELINE_REGISTRY, get_baseline, get_surrogate_label

    assert BASELINE_REGISTRY["tabpfn_nsga2_mace"] is TabPFNNSGA2MACEBaseline
    assert get_surrogate_label("tabpfn_nsga2_mace") == "tabpfn_nsga2_mace"

    from mvbo.utils.search_space import MixedVariableSearchSpace, VariableDef

    ss = MixedVariableSearchSpace(variables=[VariableDef("x", "continuous", bounds=(0.0, 1.0))])
    baseline = get_baseline(
        "tabpfn_nsga2_mace", search_space=ss, objective_fn=lambda x: float(x[0]),
        n_init=2, n_iterations=1, seed=0,
    )
    assert baseline.name == "tabpfn_nsga2_mace"
    assert baseline.nsga2_pop == 100
    assert baseline.nsga2_gens == 100


# ---------------------------------------------------------------------------
# Slow: end-to-end with a real TabPFNSurrogate (CPU). Mirrors the
# `@pytest.mark.slow` TabPFN+MCBO smoke tests in test_baselines.py.
# ---------------------------------------------------------------------------
def _make_small_mixed_space():
    """2 continuous + 1 integer (5 levels) + 1 categorical (3 levels)."""
    from mvbo.utils.search_space import MixedVariableSearchSpace, VariableDef

    ss = MixedVariableSearchSpace(variables=[
        VariableDef("x0", "continuous", bounds=(-2.0, 2.0)),
        VariableDef("x1", "continuous", bounds=(0.0, 1.0)),
        VariableDef("k", "integer", bounds=(0, 4)),
        VariableDef("c", "categorical", categories=["a", "b", "c"]),
    ])

    def obj(x):
        return float((x[0] - 0.5) ** 2 + (x[1] - 0.3) ** 2 + 0.1 * (x[2] - 2) ** 2 + 0.05 * x[3])

    return ss, obj


@pytest.mark.slow
def test_tabpfn_nsga2_mace_runs_end_to_end(monkeypatch):
    """Full run with a real (CPU) TabPFNSurrogate. Kept tiny -- NSGA-II with
    n_gen sequential forward passes per BO iter is expensive even at pop=4."""
    pytest.importorskip("tabpfn")
    pytest.importorskip("pymoo")

    monkeypatch.setattr(TabPFNNSGA2MACEBaseline, "nsga2_pop", 4)
    monkeypatch.setattr(TabPFNNSGA2MACEBaseline, "nsga2_gens", 2)

    ss, obj = _make_small_mixed_space()
    baseline = TabPFNNSGA2MACEBaseline(
        search_space=ss, objective_fn=obj, n_init=4, n_iterations=2, seed=0,
    )
    result = baseline.run()

    n_total = 4 + 2
    assert result.X_all.shape == (n_total, ss.dim)
    assert result.y_all.shape == (n_total,)
    assert len(result.best_values) == n_total
    for i in range(1, n_total):
        assert result.best_values[i] <= result.best_values[i - 1] + 1e-9
    assert result.best_x is not None

    # Discrete dims must stay on their lattices for every evaluated point.
    for i in range(result.X_all.shape[0]):
        k = float(result.X_all[i, 2])
        c = float(result.X_all[i, 3])
        assert k == int(k) and 0 <= k <= 4, f"row {i}: integer dim={k}"
        assert c == int(c) and 0 <= c <= 2, f"row {i}: categorical dim={c}"


@pytest.mark.slow
def test_tabpfn_nsga2_mace_logs_elapsed_iter_s(monkeypatch):
    """`elapsed_iter_s` (the pilot's headline measurement) must be logged
    every BO iteration."""
    pytest.importorskip("tabpfn")
    pytest.importorskip("pymoo")

    monkeypatch.setattr(TabPFNNSGA2MACEBaseline, "nsga2_pop", 4)
    monkeypatch.setattr(TabPFNNSGA2MACEBaseline, "nsga2_gens", 2)

    calls: list[dict] = []
    import mvbo.baselines.tabpfn_nsga2_mace_baseline as mod

    def _fake_log_iteration(**kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(mod, "log_iteration", _fake_log_iteration)

    ss, obj = _make_small_mixed_space()
    baseline = TabPFNNSGA2MACEBaseline(
        search_space=ss, objective_fn=obj, n_init=4, n_iterations=2, seed=0,
    )
    baseline.run()

    assert len(calls) == 2
    for call in calls:
        extra = call["extra"]
        assert "elapsed_iter_s" in extra
        assert extra["elapsed_iter_s"] >= 0.0
        assert extra["nsga2_pop"] == 4.0
        assert extra["nsga2_gens"] == 2.0
