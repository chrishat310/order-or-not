"""Tests for the `turbo_tabpfn_cei` arm (CEI-lite Milestone 2).

`TuRBOTabPFNCEIBaseline` (`mvbo.baselines.turbo_baseline`) is `turbo_tabpfn`
(TuRBO-1 + TabPFN-v3 bar-distribution EI) with `constraint_aware = True`: the
in-TR candidate score becomes `EI(x) * prod_j P(g_j(x) <= 0)`, matching the
`gp+cei` (Milestone 1) method exactly (feasibility-weighted EI, GP constraint
models) but on TuRBO's TR machinery. On an unconstrained benchmark it must
reduce to plain `turbo_tabpfn` behaviour (no constraint models fit, no crash).

Also covers `mvbo.acquisitions.constrained_ei.feasibility_probability`, the
M1 helper factored out in Milestone 2 so both CEI arms (GP `gp+cei` and this
TuRBO-TabPFN arm) share one feasibility-weight implementation.
"""

from __future__ import annotations

import pytest
import torch

from mvbo.acquisitions.constrained_ei import feasibility_probability
from mvbo.baselines import BASELINE_REGISTRY, get_baseline, get_surrogate_label
from mvbo.baselines.turbo_baseline import TuRBOTabPFNBaseline, TuRBOTabPFNCEIBaseline
from mvbo.benchmarks.benchmark_registry import get_benchmark

tabpfn_available = pytest.mark.skipif(
    not __import__("importlib").util.find_spec("tabpfn"),
    reason="tabpfn not installed",
)


class _FakeConstraintModel:
    """Minimal `.predict(X) -> (mean, var)` stub with a constant predictive,
    for isolating `feasibility_probability`'s Phi((0-mu)/sigma) math."""

    def __init__(self, mean: float, var: float) -> None:
        self.mean = float(mean)
        self.var = float(var)

    def predict(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = X.shape[0]
        mean = torch.full((n,), self.mean, dtype=torch.float64)
        var = torch.full((n,), self.var, dtype=torch.float64)
        return mean, var


# ---------------------------------------------------------------------------
# feasibility_probability unit tests
# ---------------------------------------------------------------------------


def test_feasibility_probability_empty_models_is_ones():
    X = torch.zeros((4, 3), dtype=torch.float64)
    pf = feasibility_probability(X, [])
    assert torch.allclose(pf, torch.ones(4, dtype=torch.float64))


def test_feasibility_probability_mean_zero_near_half():
    """mu=0, var->0: z=(0-0)/sigma=0 regardless of sigma -> Phi(0)=0.5."""
    X = torch.zeros((3, 2), dtype=torch.float64)
    model = _FakeConstraintModel(mean=0.0, var=1e-10)
    pf = feasibility_probability(X, [model])
    assert torch.allclose(pf, torch.full((3,), 0.5, dtype=torch.float64), atol=1e-3)


def test_feasibility_probability_strongly_negative_mean_near_one():
    """Strongly negative mean (deep in the feasible region g<=0) -> P(feasible) ~ 1."""
    X = torch.zeros((3, 2), dtype=torch.float64)
    model = _FakeConstraintModel(mean=-10.0, var=1e-4)
    pf = feasibility_probability(X, [model])
    assert torch.all(pf > 0.999)


def test_feasibility_probability_strongly_positive_mean_near_zero():
    """Strongly positive mean (deep in the infeasible region g>0) -> P(feasible) ~ 0."""
    X = torch.zeros((3, 2), dtype=torch.float64)
    model = _FakeConstraintModel(mean=10.0, var=1e-4)
    pf = feasibility_probability(X, [model])
    assert torch.all(pf < 0.001)


def test_feasibility_probability_is_product_across_constraints():
    """Two independent constraints -> the joint feasibility prob is the product
    of the per-constraint probabilities (both ~0.5 here -> product ~0.25)."""
    X = torch.zeros((2, 2), dtype=torch.float64)
    m1 = _FakeConstraintModel(mean=0.0, var=1e-10)
    m2 = _FakeConstraintModel(mean=0.0, var=1e-10)
    pf = feasibility_probability(X, [m1, m2])
    assert torch.allclose(pf, torch.full((2,), 0.25, dtype=torch.float64), atol=1e-3)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def test_registry_resolves_turbo_tabpfn_cei():
    assert BASELINE_REGISTRY["turbo_tabpfn_cei"] is TuRBOTabPFNCEIBaseline
    assert get_surrogate_label("turbo_tabpfn_cei") == "turbo_tabpfn_cei"


def test_get_baseline_constructs_turbo_tabpfn_cei():
    bm = get_benchmark("mixed_ackley")
    baseline = get_baseline(
        "turbo_tabpfn_cei",
        search_space=bm.search_space,
        objective_fn=bm,
        n_init=2,
        n_iterations=0,
        seed=0,
    )
    assert isinstance(baseline, TuRBOTabPFNCEIBaseline)
    assert baseline.name == "turbo_tabpfn_cei"
    assert baseline.surrogate_label == "turbo_tabpfn_cei"
    assert baseline.constraint_aware is True
    # The parent (non-CEI) class must default to constraint_aware=False --
    # this is the "every existing arm keeps its exact current behaviour" gate.
    assert TuRBOTabPFNBaseline.constraint_aware is False


# ---------------------------------------------------------------------------
# Unconstrained benchmark: must reduce to plain turbo_tabpfn (no crash, no
# constraint models fit).
# ---------------------------------------------------------------------------


@tabpfn_available
def test_turbo_tabpfn_cei_reduces_to_unconstrained_behaviour_on_synthetic_benchmark():
    bm = get_benchmark("mixed_ackley")
    baseline = TuRBOTabPFNCEIBaseline(
        search_space=bm.search_space,
        objective_fn=bm,
        n_init=6,
        n_iterations=4,
        seed=0,
    )
    result = baseline.run()

    assert result.X_all.shape[0] == 6 + 4
    assert result.y_all.shape[0] == 6 + 4
    # mixed_ackley has no constraint notion (no last_eval_info) -> the
    # constraint-aware bookkeeping never triggers; constraint_models stays [].
    assert baseline._constraint_models == []


# ---------------------------------------------------------------------------
# speed_reducer_canonical (11 constraints): the genuinely constraint-aware path.
# ---------------------------------------------------------------------------


@tabpfn_available
def test_turbo_tabpfn_cei_runs_on_speed_reducer_canonical():
    bm = get_benchmark("speed_reducer_canonical")
    baseline = TuRBOTabPFNCEIBaseline(
        search_space=bm.search_space,
        objective_fn=bm,
        n_init=8,
        n_iterations=5,
        seed=0,
    )
    result = baseline.run()

    n_evaluated = 8 + 5
    assert result.X_all.shape[0] == n_evaluated
    assert result.y_all.shape[0] == n_evaluated
    assert len(result.best_values) == n_evaluated
    # speed_reducer_canonical reports 11 constraints in last_eval_info; the
    # constraint GPs fit in run() (see _fit_constraint_models) must reflect
    # that column count by the time the run finishes.
    assert len(baseline._constraint_models) == 11
