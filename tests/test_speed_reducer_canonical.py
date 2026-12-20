"""Tests for the canonical (11-constraint) Golinski speed-reducer benchmark.

`speed_reducer_canonical` (mvbo.benchmarks.speed_reducer_canonical) is a
native, from-scratch implementation of the canonical Golinski gearbox --
independent of bocode -- built to replace the registry's `speed_reducer`
(bocode Engineering.SpeedReducer), which implements a NON-canonical variant
(9 constraints, 1.69e6 in g5) whose true optimum is ~2885, not the stated
2994.471066.

The known-feasible point below is the SLSQP-verified optimum (this session,
2000 restarts + a tight local polish, scipy.optimize.minimize method="SLSQP",
x4=L2 bounded to [7.3, 8.3]): x* = (b=3.5, m=0.7, z=17, L1=7.3, L2=7.7153,
d1=3.3502, d2=5.2867), weight = 2994.4710790990544.
"""

from __future__ import annotations

import pytest
import torch

from mvbo.benchmarks.benchmark_registry import get_benchmark
from mvbo.benchmarks.speed_reducer_canonical import SpeedReducerCanonical

# SLSQP-verified optimum (this session; see module docstring above).
_SLSQP_X_STAR = [3.50000001, 0.7, 17.0, 7.30000002, 7.71531994, 3.35021469, 5.28665447]
_SLSQP_OPTIMUM = 2994.4710790990544


def test_search_space_is_7d_with_one_integer_dim():
    bm = get_benchmark("speed_reducer_canonical")
    ss = bm.search_space
    assert ss.dim == 7
    assert ss.integer_dims == [2]
    assert ss.continuous_dims == [0, 1, 3, 4, 5, 6]
    assert ss.categorical_dims == []
    # x2 (z, pinion tooth count) bounds
    assert ss.variables[2].bounds == (17, 28)
    # x4 (L2): 7.3, NOT 7.8 -- see module docstring's SLSQP bound-set verification.
    assert ss.variables[4].bounds == (7.3, 8.3)


def test_eleven_constraints_returned_in_last_eval_info():
    """`last_eval_info["constraints"]` must carry all 11 canonical g_j(x)
    values (g1-g9 corrected + g10, g11 added), not bocode's 9."""
    bm = get_benchmark("speed_reducer_canonical")
    x = torch.tensor(_SLSQP_X_STAR, dtype=torch.float64)

    bm(x)

    info = bm.last_eval_info
    assert isinstance(info, dict)
    assert {"raw_objective", "constraints", "violation", "feasible"} <= set(info)
    assert isinstance(info["constraints"], list)
    assert len(info["constraints"]) == 11
    assert all(isinstance(g, float) for g in info["constraints"])


def test_known_feasible_point_reports_feasible_and_near_optimal():
    """The SLSQP-verified optimum must round-trip as feasible with
    raw_objective within a few % of the SLSQP-verified optimum."""
    bm = get_benchmark("speed_reducer_canonical")
    x = torch.tensor(_SLSQP_X_STAR, dtype=torch.float64)

    y = bm(x)

    info = bm.last_eval_info
    assert info["feasible"] is True
    assert info["violation"] == 0.0
    assert info["raw_objective"] == pytest.approx(_SLSQP_OPTIMUM, rel=0.03)
    # Feasible point: no penalty added, so the returned (penalised) value
    # equals the raw objective.
    assert y == pytest.approx(_SLSQP_OPTIMUM, rel=0.03)


def test_infeasible_point_is_penalised_and_capped():
    bm = get_benchmark("speed_reducer_canonical")
    lo = torch.tensor([v.bounds[0] for v in bm.search_space.variables], dtype=torch.float64)

    y = bm(lo)

    info = bm.last_eval_info
    assert info["feasible"] is False
    assert info["violation"] > 0.0
    assert y >= 1.0e5  # heavy soft penalty (same convention as _BocodeAdapter)
    assert y <= 1.0e6  # capped


def test_optimal_value_returns_slsqp_verified_constant():
    bm = get_benchmark("speed_reducer_canonical")
    assert bm.optimal_value() == pytest.approx(2994.4711, abs=1e-4)
    # Direct-class construction (bypassing the registry) must agree.
    assert SpeedReducerCanonical().optimal_value() == bm.optimal_value()


def test_z_is_rounded_to_nearest_int_before_eval():
    """A non-integer z proposal (as the acquisition optimizer's continuous
    relaxation may produce mid-optimisation) must be rounded before eval, not
    passed through raw into the g(x)/weight(x) formulas."""
    bm = get_benchmark("speed_reducer_canonical")
    x_frac = torch.tensor(_SLSQP_X_STAR, dtype=torch.float64).clone()
    x_frac[2] = 17.4  # should round to 17, matching _SLSQP_X_STAR's z=17.0

    y_frac = bm(x_frac)
    n_constraints_frac = len(bm.last_eval_info["constraints"])

    x_int = torch.tensor(_SLSQP_X_STAR, dtype=torch.float64)
    y_int = bm(x_int)

    assert n_constraints_frac == 11
    assert y_frac == pytest.approx(y_int, rel=1e-9)
