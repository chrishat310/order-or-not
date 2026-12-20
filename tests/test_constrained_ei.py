"""Tests for the "cei" acquisition (feasibility-weighted EI, CEI-lite).

`mvbo.acquisitions.constrained_ei.ConstrainedExpectedImprovement` wraps a
base `ExpectedImprovement` with per-constraint feasibility probabilities.
`bo_loop.BayesianOptimizationLoop._build_cei_acquisition` dispatches on
`acquisition == "cei"`: falls back to plain EI when the objective has no
constraint notion (`_G_all is None`), otherwise fits one fresh `GPSurrogate`
per constraint column and builds the CEI acquisition from them.
"""

from __future__ import annotations

import pytest
import torch

from mvbo.benchmarks.benchmark_registry import get_benchmark
from mvbo.bo_loop import BayesianOptimizationLoop, BOConfig
from mvbo.surrogates.gp_surrogate import GPSurrogate


def test_cei_reduces_to_ei_on_unconstrained_benchmark():
    """On a synthetic unconstrained benchmark, acquisition="cei" must fall
    back to plain EI and propose the IDENTICAL sequence of points as
    acquisition="ei" for a fixed seed (CEI is a no-op-equivalent there)."""
    bm_ei = get_benchmark("mixed_ackley")
    bm_cei = get_benchmark("mixed_ackley")

    cfg_kwargs = dict(n_init=5, n_iterations=3, n_candidates=100, seed=0)
    loop_ei = BayesianOptimizationLoop(
        surrogate=GPSurrogate(),
        search_space=bm_ei.search_space,
        objective_fn=bm_ei,
        config=BOConfig(acquisition="ei", **cfg_kwargs),
    )
    loop_cei = BayesianOptimizationLoop(
        surrogate=GPSurrogate(),
        search_space=bm_cei.search_space,
        objective_fn=bm_cei,
        config=BOConfig(acquisition="cei", **cfg_kwargs),
    )

    res_ei = loop_ei.run()
    res_cei = loop_cei.run()

    assert torch.allclose(res_ei.X_all, res_cei.X_all)
    assert torch.allclose(res_ei.y_all, res_cei.y_all)
    # No constraint notion on this benchmark -> CEI buffers stay None (no-op).
    assert loop_cei._G_all is None
    assert loop_cei._raw_obj_all is None


@pytest.fixture(scope="module")
def _speed_reducer_cei_run():
    """A short CEI run on speed_reducer_canonical (n_init=8, n_iter=5, seed=0,
    GP surrogate) -- module-scoped so the (slow: 12 GP fits/iter) run is
    shared across the tests that only inspect its bookkeeping."""
    bm = get_benchmark("speed_reducer_canonical")
    config = BOConfig(n_init=8, n_iterations=5, n_candidates=200, seed=0, acquisition="cei")
    loop = BayesianOptimizationLoop(
        surrogate=GPSurrogate(),
        search_space=bm.search_space,
        objective_fn=bm,
        config=config,
    )
    result = loop.run()
    return loop, result


@pytest.fixture(scope="module")
def _speed_reducer_penalty_ei_run():
    """The acquisition-matched penalty-EI counterpart (same benchmark, seed,
    budget, surrogate) for the feasible-fraction comparison below."""
    bm = get_benchmark("speed_reducer_canonical")
    config = BOConfig(n_init=8, n_iterations=5, n_candidates=200, seed=0, acquisition="ei")
    loop = BayesianOptimizationLoop(
        surrogate=GPSurrogate(),
        search_space=bm.search_space,
        objective_fn=bm,
        config=config,
    )
    result = loop.run()
    return loop, result


def test_cei_runs_on_speed_reducer_canonical_without_error(_speed_reducer_cei_run):
    """CEI must run end-to-end on a genuinely constrained benchmark and leave
    `_G_all` at shape (n_evaluated, 11) with feasibility bookkeeping populated."""
    loop, result = _speed_reducer_cei_run
    n_evaluated = result.X_all.shape[0]
    assert n_evaluated == 8 + 5  # n_init + n_iterations (batch_size=1)

    assert loop._G_all is not None
    assert loop._G_all.shape == (n_evaluated, 11)
    assert loop._raw_obj_all is not None
    assert loop._raw_obj_all.shape == (n_evaluated,)

    # Feasibility bookkeeping (shared with the penalty-EI path) populated.
    assert loop._n_feasible_total >= 0
    assert isinstance(loop._n_feasible_total, int)


def test_cei_feasible_fraction_at_least_penalty_ei(
    _speed_reducer_cei_run, _speed_reducer_penalty_ei_run
):
    """CEI-selected candidates should have a higher (smoke-level: at least as
    high) feasible fraction than plain penalty-EI over a short paired run."""
    loop_cei, res_cei = _speed_reducer_cei_run
    loop_ei, res_ei = _speed_reducer_penalty_ei_run

    frac_cei = loop_cei._n_feasible_total / res_cei.X_all.shape[0]
    frac_ei = loop_ei._n_feasible_total / res_ei.X_all.shape[0]

    assert frac_cei >= frac_ei
