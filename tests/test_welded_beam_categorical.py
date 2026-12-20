"""Tests for the mixed-CATEGORICAL welded-beam benchmark.

Verifies: genuine categorical search space, the steel arm reproduces the
canonical Coello & Montes (2002) optimum, the categorical material changes the
objective (cost-factor ordering), and infeasible points are penalised + capped.
"""

import pytest
import torch

from mvbo.benchmarks.synthetic import WeldedBeamCategorical

# canonical Coello & Montes (2002) optimum geometry (h, l, t, b)
_CANONICAL_X = [0.2057, 3.4705, 9.0366, 0.2057]


def test_search_space_is_genuinely_mixed_categorical():
    ss = WeldedBeamCategorical().search_space
    assert len(ss.continuous_dims) == 4
    assert ss.integer_dims == []           # NOT ordinal/integer
    assert ss.categorical_dims == [4]      # genuine nominal categorical
    assert ss.cat_cardinalities == [3]


def test_steel_arm_reproduces_canonical_optimum():
    b = WeldedBeamCategorical()
    cost = b(torch.tensor(_CANONICAL_X + [0.0]))  # material idx 0 == steel
    # ~1.748; residual vs 1.7249 is the rounded, constraint-active literature x*
    assert cost == pytest.approx(1.7249, abs=0.05)
    assert b.optimal_value() == pytest.approx(1.7249)


def test_material_changes_objective_with_cost_ordering():
    b = WeldedBeamCategorical()
    xg = [0.3, 5.0, 8.0, 0.4]  # a feasible interior point for all materials
    steel = b(torch.tensor(xg + [0.0]))
    aluminum = b(torch.tensor(xg + [1.0]))
    titanium = b(torch.tensor(xg + [2.0]))
    assert max(steel, aluminum, titanium) < 100.0          # all feasible (no penalty cap)
    assert steel < aluminum < titanium                     # cost-factor 1.0 < 1.1 < 8.0


def test_infeasible_point_is_penalised_and_capped():
    b = WeldedBeamCategorical()
    bad = b(torch.tensor([0.13, 0.2, 0.2, 0.13, 0.0]))
    assert bad >= 1.0e5      # heavy soft penalty
    assert bad <= 1.0e6      # capped (BoCode adapter convention)


def test_material_index_is_clamped():
    b = WeldedBeamCategorical()
    xg = [0.3, 5.0, 8.0, 0.4]
    # out-of-range indices clamp to valid material range (no crash)
    assert b(torch.tensor(xg + [5.0])) == b(torch.tensor(xg + [2.0]))
    assert b(torch.tensor(xg + [-1.0])) == b(torch.tensor(xg + [0.0]))
