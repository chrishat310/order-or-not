"""Tests for the mixed-CATEGORICAL coil-spring benchmark.

Verifies: the canonical Sandgren (1990) fixed-material anchor reproduces the
textbook best-known cost via the shared `_physics` helper, the search space is
genuinely mixed (continuous D / integer N, d_idx / categorical material), the
categorical material both re-scales the objective (cost-factor ordering) and
changes the feasible region (a geometry can be feasible for one material and
infeasible for another), tau_allow(d) is monotone decreasing in wire diameter
for every material, the penalty convention matches `WeldedBeamCategorical`
(capped at `_CAP`, weight `_PENALTY` == 1e5), and both registry keys resolve.
"""

import math

import pytest
import torch

from mvbo.benchmarks.benchmark_registry import get_benchmark
from mvbo.benchmarks.synthetic import SpringMaterial

# canonical Sandgren (1990) fixed-material best-known point (D, N, d @ d_idx=4)
_CANONICAL_D = 1.2230
_CANONICAL_N = 9
_CANONICAL_D_WIRE = 0.283
_CANONICAL_D_IDX = 4
_CANONICAL_COST = 2.6586


def test_canonical_anchor():
    """The canonical fixed-material anchor (tau_allow=189000 psi const,
    G=11.5e6, cost_rel=1.0) is feasible within tolerance and matches the
    textbook best-known cost 2.6586.

    Hand-checked reference values from the task spec: tau ~ 188022 psi,
    Kr ~ 560.1 lb/in, l_f ~ 5.054 in, (F_max-F_p)/Kr ~ 1.2498 in, cost ~ 2.658.
    An independent from-scratch derivation (same formulas) gives tau =
    187986.9, Kr = 560.056, l_f = 5.054185, work_defl = 1.249874, cost =
    2.658470 -- Kr/l_f/work_defl/cost agree with the hand-check to 4-5
    significant figures; only tau differs by ~0.02% (~35 psi out of 188k),
    consistent with the hand-check's own rounding of the 4-decimal x*
    (tau is the most sensitive quantity to the last digit of D/d through the
    Wahl factor). tau's assertion below therefore uses a looser but still
    bug-catching tolerance than the other four quantities.
    """
    phys = SpringMaterial._canonical_eval(_CANONICAL_D, _CANONICAL_N, _CANONICAL_D_WIRE)

    assert all(gi <= 1e-3 for gi in phys["g"]), phys["g"]  # feasible within tolerance
    assert phys["tau"] == pytest.approx(188022.0, abs=60.0)
    assert phys["Kr"] == pytest.approx(560.1, abs=0.1)
    assert phys["l_f"] == pytest.approx(5.054, abs=1e-2)
    assert phys["work_defl"] == pytest.approx(1.2498, abs=1e-3)
    assert phys["cost"] == pytest.approx(_CANONICAL_COST, abs=1e-2)


def test_search_space_contract():
    ss = SpringMaterial().search_space
    assert ss.dim == 4
    assert ss.continuous_dims == [0]
    assert ss.integer_dims == [1, 2]
    assert ss.categorical_dims == [3]
    assert ss.cat_cardinalities == [4]

    D_var, N_var, d_idx_var, mat_var = ss.variables
    assert D_var.bounds == (0.6, 3.0)
    assert N_var.bounds == (1, 70)
    assert d_idx_var.bounds == (0, 10)
    assert mat_var.categories == ["hard_drawn", "music", "chrome_vanadium", "chrome_silicon"]


def test_materials_change_objective():
    """At a fixed geometry that is feasible for ALL four materials (D=2.0,
    N=21, d_idx=10 -> d=0.5, verified by grid search to carry zero penalty
    for every material), the penalized value equals the pure cost and orders
    strictly by cost_rel: hard_drawn < music < chrome_vanadium < chrome_silicon.
    """
    b = SpringMaterial()
    D, N, d_idx = 2.0, 21, 10

    values = []
    for mat_idx, mat in enumerate(b._MAT_KEYS):
        x = torch.tensor([D, float(N), float(d_idx), float(mat_idx)])
        val = b(x)
        d = b._D_WIRE[d_idx]
        cost_rel = b._MATERIALS[mat][4]
        pure_cost = cost_rel * math.pi**2 * D * d**2 * (N + 2) / 4
        # rel=1e-5: torch.tensor(...) defaults to float32, so this is a
        # float32-vs-float64 precision floor, not a bug-catching tolerance.
        assert val == pytest.approx(pure_cost, rel=1e-5)  # no penalty active (feasible)
        values.append(val)

    hard, music, chrome_v, chrome_s = values
    assert hard < music < chrome_v < chrome_s


def test_materials_change_feasibility():
    """A geometry that is feasible for chrome_silicon but infeasible
    (penalised) for hard_drawn: D=0.95, N=26, d_idx=5 (d=0.307) -- found by
    grid search over the search space. Demonstrates the categorical material
    genuinely changes the feasible region, not just the objective scale.
    """
    b = SpringMaterial()
    D, N, d_idx = 0.95, 26, 5
    d = b._D_WIRE[d_idx]

    hard_idx = b._MAT_KEYS.index("hard_drawn")
    cs_idx = b._MAT_KEYS.index("chrome_silicon")

    x_hard = torch.tensor([D, float(N), float(d_idx), float(hard_idx)])
    x_cs = torch.tensor([D, float(N), float(d_idx), float(cs_idx)])

    val_hard = b(x_hard)
    val_cs = b(x_cs)

    pure_cost_hard = b._MATERIALS["hard_drawn"][4] * math.pi**2 * D * d**2 * (N + 2) / 4
    pure_cost_cs = b._MATERIALS["chrome_silicon"][4] * math.pi**2 * D * d**2 * (N + 2) / 4

    assert val_hard > pure_cost_hard + 1.0  # penalty active -> infeasible
    # rel=1e-5: torch.tensor(...) defaults to float32 (see comment in
    # test_materials_change_objective).
    assert val_cs == pytest.approx(pure_cost_cs, rel=1e-5)  # no penalty -> feasible


def test_allowable_monotone():
    """tau_allow(d) = xi * A*1000 / d**m is decreasing in d for every
    material (m > 0 for all four)."""
    b = SpringMaterial()
    for mat, (_G, A, m, xi, _cost_rel) in b._MATERIALS.items():
        assert m > 0
        allowables = [SpringMaterial._tau_allow(d, A, m, xi) for d in b._D_WIRE]
        assert all(a1 > a2 for a1, a2 in zip(allowables, allowables[1:])), (mat, allowables)


def test_penalty_convention():
    assert SpringMaterial._PENALTY == 1.0e5
    assert SpringMaterial._CAP == 1.0e6

    b = SpringMaterial()
    # absurd: max D, thinnest wire, minimal N -> huge stress + huge free length
    bad = b(torch.tensor([3.0, 1.0, 0.0, 0.0]))
    assert bad == pytest.approx(SpringMaterial._CAP)


def test_registry():
    b1 = get_benchmark("spring_material")
    b2 = get_benchmark("spring_mat")
    assert isinstance(b1, SpringMaterial)
    assert isinstance(b2, SpringMaterial)
