"""Tests for per-evaluation feasibility/constraint-violation logging.

Engineering benchmarks (via bocode) fold constraint violations into a
quadratic penalty inside the benchmark callable, so raw constraint values
are never returned to the caller. Benchmarks that expose them stash them on
`self.last_eval_info` (e.g. SpeedReducerCanonical); the released
`_BocodeAdapter` does not, see `_ADAPTER_SKIP` below. `BaseBenchmark`
declares the same attribute defaulting to `None` for benchmarks with no
constraint notion (e.g. purely synthetic functions).
"""

from __future__ import annotations

import math

import pytest
import torch

from mvbo.benchmarks.benchmark_registry import get_benchmark

pytest.importorskip("bocode", reason="bocode required for engineering benchmarks")

# The released `_BocodeAdapter` does not stash per-evaluation constraint info:
# the attribute was added on a development branch and is not part of the code
# that produced the paper's runs. Adding it would change what the BO loop and
# TuRBO record, so these three tests are skipped rather than the adapter changed.
_ADAPTER_SKIP = pytest.mark.skip(
    reason="released _BocodeAdapter does not populate last_eval_info"
)


@_ADAPTER_SKIP
def test_infeasible_point_reports_violation_and_raw_objective() -> None:
    """An extreme (lower-bound) point on pressure_vessel is infeasible; the
    stashed info must expose the pre-penalty objective and a positive
    violation, distinct from the returned (penalized/clamped) value."""
    bm = get_benchmark("pressure_vessel")
    lo = torch.tensor(
        [v.bounds[0] for v in bm.search_space.variables], dtype=torch.float64
    )

    y = bm(lo)

    info = bm.last_eval_info
    assert isinstance(info, dict)
    assert {"raw_objective", "constraints", "violation", "feasible"} <= set(info)

    assert info["violation"] > 0.0
    assert info["feasible"] is False

    assert isinstance(info["raw_objective"], float)
    assert math.isfinite(info["raw_objective"])
    assert info["raw_objective"] != y


@_ADAPTER_SKIP
def test_constraints_list_matches_problem_num_constraints() -> None:
    """`last_eval_info["constraints"]` should be the raw per-constraint g(x)
    values, one per constraint the wrapped bocode problem reports."""
    bm = get_benchmark("pressure_vessel")
    hi = torch.tensor(
        [v.bounds[1] for v in bm.search_space.variables], dtype=torch.float64
    )

    bm(hi)

    info = bm.last_eval_info
    constraints = info["constraints"]
    assert isinstance(constraints, list)
    assert len(constraints) > 0
    assert all(isinstance(g, float) for g in constraints)

    expected_n = getattr(bm._problem, "num_constraints", None)
    if expected_n is not None:
        assert len(constraints) == expected_n


@_ADAPTER_SKIP
def test_bo_loop_counts_init_design_feasibility() -> None:
    """The initial Sobol design's feasibility must be counted before the
    iteration loop overwrites `_last_batch_eval_infos`: a feasible init point
    yields `first_feasible_iter == 0` ("already feasible in the initial
    design") and `_n_feasible_total` at least the init feasible count."""
    from mvbo.bo_loop import BayesianOptimizationLoop, BOConfig
    from mvbo.surrogates.gp_surrogate import GPSurrogate

    bm = get_benchmark("pressure_vessel")
    config = BOConfig(n_init=4, n_iterations=1, n_candidates=50, seed=0)

    # Independently recompute the init design's feasibility (same Sobol
    # sample, fresh benchmark instance) so the assertions below are
    # conditional on the observed init state, not a hard-coded seed quirk.
    bm_probe = get_benchmark("pressure_vessel")
    X_init = bm_probe.search_space.sample_sobol(config.n_init, seed=config.seed)
    n_feasible_init = 0
    for i in range(X_init.shape[0]):
        bm_probe(X_init[i])
        n_feasible_init += int(bm_probe.last_eval_info["feasible"])

    loop = BayesianOptimizationLoop(
        surrogate=GPSurrogate(),
        search_space=bm.search_space,
        objective_fn=bm,
        config=config,
    )
    loop.run()

    assert loop._n_feasible_total >= n_feasible_init
    if n_feasible_init > 0:
        assert loop._first_feasible_iter == 0
    # seed=0 is known to contain feasible init points; guard against a silent
    # upstream sampling change turning the interesting branch into a no-op.
    assert n_feasible_init > 0, "expected seed=0 init design to contain a feasible point"


def test_synthetic_benchmark_leaves_last_eval_info_none() -> None:
    """Non-adapter benchmarks (no constraint notion) must not populate
    `last_eval_info` — the `BaseBenchmark` default of `None` is untouched."""
    bm = get_benchmark("mixed_ackley")
    x = bm.search_space.sample_random(1)[0]

    bm(x)

    assert getattr(bm, "last_eval_info", None) is None
