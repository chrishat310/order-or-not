"""Tests for the mixed-CATEGORICAL cantilever cross-section-shape benchmark.

Verifies: the shared `_physics` helper reproduces the nominal-by-construction
per-shape section properties (rect/ellipse/box/ibeam give genuinely DIFFERENT
A(b,h), I(b,h) at the same (b,h) -- the categorical swaps the FUNCTIONAL FORM,
not just a constant), the search space is genuinely mixed (continuous b, h /
categorical shape), the categorical shape both changes the objective and
changes the feasible region (a geometry feasible for one shape can be
infeasible for another), the penalty convention matches `WeldedBeamCategorical`
/ `SpringMaterial` (capped at `_CAP`, weight `_PENALTY` == 1e5), both registry
keys resolve, and the DIVERSE-active-set anchor holds: with only the two
constraints (bending stress g1, tip deflection g2 -- NO slenderness cap), the
per-shape conditional optima bind on DIFFERENT constraints (box is
STRESS-limited, rect is DEFLECTION-limited), which is exactly the property
`WeldedBeamCategorical` lacks and the reason this cell exists. `box` is the
global winner at the shipped instance (3.629362, stress-limited); `rect` is the
runner-up (4.054801, deflection-limited). Verified in
`Test/scratch/cantilever_section_sweeps/`.
"""

import math

import pytest
import torch

from mvbo.benchmarks.benchmark_registry import get_benchmark
from mvbo.benchmarks.synthetic import CantileverSection

# SLSQP-VERIFIED global optimum at the shipped instance (P=1000, handbook cost
# factors): the `box` shape wins (STRESS-limited); `rect` is the runner-up
# (DEFLECTION-limited). Two constraints only (stress + deflection). See
# Test/scratch/cantilever_section_sweeps/ for the full sweep.
_VERIFIED_OPTIMAL = 3.629362
_VERIFIED_WINNER = "box"
_VERIFIED_RUNNERUP = "rect"
_VERIFIED_RUNNERUP_F = 4.054801

_P, _L, _E, _SIGMA_ALLOW, _DELTA_MAX = 1000.0, 100.0, 30.0e6, 30000.0, 0.5

# b rails to its lower bound (0.5) for every shape -- correct depth-efficiency
# mechanics (see class docstring). box optimum: STRESS-limited at (0.5, 13.559);
# rect optimum: DEFLECTION-limited at (0.5, 8.1096, deflection closed form
# h*=(4 P L**3/(E DELTA_MAX b))**(1/3) at b=0.5).
_B_MIN = 0.5
_BOX_H = 13.559085598825092
_RECT_H = (4 * _P * _L**3 / (_E * _DELTA_MAX * _B_MIN)) ** (1 / 3)  # 8.109602660764534


def test_diverse_active_set_anchor():
    """The two-constraint formulation gives DIVERSE per-shape active sets --
    box's conditional optimum is STRESS-limited (g1 active, g2 slack) while
    rect's is DEFLECTION-limited (g2 active, g1 slack). This is the
    `WeldedBeamCategorical`-identical-active-set-weakness FIX and the reason
    the cell exists. b rails to its lower bound (0.5) for both -- correct
    depth-efficiency mechanics, NOT a bug (see class docstring).
    """
    phys_box = CantileverSection._canonical_eval(_B_MIN, _BOX_H, "box")
    assert len(phys_box["g"]) == 2, "must be exactly TWO constraints (no slenderness)"
    assert all(gi <= 1e-6 for gi in phys_box["g"]), phys_box["g"]  # feasible
    assert phys_box["g"][0] == pytest.approx(0.0, abs=1e-5)  # g1 STRESS active
    assert phys_box["g"][1] < -1e-3                          # g2 deflection SLACK
    assert phys_box["cost"] == pytest.approx(_VERIFIED_OPTIMAL, rel=1e-5)

    phys_rect = CantileverSection._canonical_eval(_B_MIN, _RECT_H, "rect")
    assert all(gi <= 1e-6 for gi in phys_rect["g"]), phys_rect["g"]  # feasible
    assert phys_rect["g"][1] == pytest.approx(0.0, abs=1e-6)  # g2 DEFLECTION active
    assert phys_rect["g"][0] < -0.1                           # g1 stress SLACK
    assert phys_rect["cost"] == pytest.approx(_VERIFIED_RUNNERUP_F, rel=1e-5)

    # the two shapes bind on DIFFERENT constraints -> diverse active sets
    box_active = [i for i, gi in enumerate(phys_box["g"]) if gi > -1e-3]
    rect_active = [i for i, gi in enumerate(phys_rect["g"]) if gi > -1e-3]
    assert box_active == [0] and rect_active == [1]  # stress vs deflection


def test_search_space_contract():
    ss = CantileverSection().search_space
    assert ss.dim == 3
    assert ss.continuous_dims == [0, 1]
    assert ss.integer_dims == []
    assert ss.categorical_dims == [2]
    assert ss.cat_cardinalities == [4]

    b_var, h_var, shape_var = ss.variables
    assert b_var.bounds == (0.5, 10.0)
    assert h_var.bounds == (0.5, 20.0)
    assert shape_var.categories == ["rect", "ellipse", "box", "ibeam"]


def test_nominal_by_construction_sanity():
    """The categorical swaps the FUNCTIONAL FORM of A(b,h)/I(b,h): at a FIXED
    (b, h), the 4 shapes' second moments of area I are all DIFFERENT (the
    spec's literal nominal-by-construction requirement). NOTE: area A is NOT
    asserted pairwise-distinct here -- box and ibeam's areas can coincide at
    specific (b, h) (verified e.g. at b=2, h=4: both give A=2.24, since
    inner_b*inner_h and inner_w*inner_h happen to have equal products there
    even though I differs) -- a benign geometric coincidence, not a bug, so
    I (not A) is the property this test relies on."""
    b = CantileverSection()
    b_val, h_val = 2.0, 4.0
    A_vals, I_vals = [], []
    for shape in b._SHAPES:
        A, I = b._section_props(b_val, h_val, shape)
        A_vals.append(A)
        I_vals.append(I)
    assert len(set(round(v, 8) for v in I_vals)) == 4, I_vals  # all 4 distinct
    # sanity: solid rect has the largest A and I at fixed (b,h); hollow shapes less
    assert A_vals[0] == max(A_vals)  # rect
    assert I_vals[0] == max(I_vals)  # rect


def test_shape_changes_objective():
    """At a fixed geometry that is feasible for ALL four shapes (b=3.0, h=15.0
    -- verified by grid search to carry zero penalty for every shape), the
    penalized value equals the pure cost cost_factor[shape] * A(b,h,shape),
    cross-checked here against an INDEPENDENTLY-written area formula per
    shape (not calling `_section_props`).

    NOTE (spec divergence, documented not silently dropped): the generic
    TESTS template expects cross-shape values to "order by the cost/forming
    factor" (cost_factor: rect 1.0 < ellipse 1.35 < box 2.6 < ibeam 3.4).
    That ordering assumption holds for `SpringMaterial`/`WeldedBeamCategorical`
    because their categorical swaps ONLY a scalar multiplying an otherwise
    shape/material-INDEPENDENT geometry term. `CantileverSection`'s
    categorical is nominal-by-construction on the GEOMETRY itself
    (A(b,h,shape) differs by shape, often by a much larger factor than
    cost_factor), so cost_factor ordering need not -- and at this point does
    NOT -- hold: verified actual order at b=3,h=15 is
    box(27.144) < ibeam(42.840) < rect(45.000) < ellipse(47.713), NOT the
    cost_factor order rect < ellipse < box < ibeam. This test instead checks
    the honest property: the categorical genuinely changes the objective
    (values pairwise distinct) and each value matches its own independently
    -derived cost_factor * A(shape).
    """
    bench = CantileverSection()
    b_val, h_val = 3.0, 15.0
    wall = CantileverSection._WALL

    def independent_area(shape):
        if shape == "rect":
            return b_val * h_val
        if shape == "ellipse":
            return math.pi * b_val * h_val / 4.0
        if shape == "box":
            t = wall * min(b_val, h_val)
            return b_val * h_val - (b_val - 2 * t) * (h_val - 2 * t)
        if shape == "ibeam":
            twb, tf = wall * b_val, wall * h_val
            return b_val * h_val - (b_val - twb) * (h_val - 2 * tf)
        raise ValueError(shape)

    values = {}
    for shape_idx, shape in enumerate(bench._SHAPES):
        x = torch.tensor([b_val, h_val, float(shape_idx)])
        val = bench(x)
        pure_cost = bench._COST_FACTOR[shape] * independent_area(shape)
        # rel=1e-5: torch.tensor(...) defaults to float32, so this is a
        # float32-vs-float64 precision floor, not a bug-catching tolerance.
        assert val == pytest.approx(pure_cost, rel=1e-5)  # no penalty active (feasible)
        values[shape] = val

    assert len(set(round(v, 6) for v in values.values())) == 4  # categorical changes objective
    # verified actual ordering (NOT cost_factor order -- see docstring above)
    assert values["box"] < values["ibeam"] < values["rect"] < values["ellipse"]


def test_shape_changes_feasibility():
    """A geometry that is feasible for `rect` but clearly infeasible
    (penalised) for `box`: b=2.4328247864234216, h=5.615110138616066 (found
    by random search over the search space). Demonstrates the categorical
    shape genuinely changes the feasible region, not just the objective
    scale -- rect's solid section clears the stress & deflection limits
    there, while box's much smaller hollow-section I at the SAME footprint
    pushes stress & deflection far past their limits.
    """
    bench = CantileverSection()
    b_val, h_val = 2.4328247864234216, 5.615110138616066

    rect_idx = bench._SHAPES.index("rect")
    box_idx = bench._SHAPES.index("box")

    x_rect = torch.tensor([b_val, h_val, float(rect_idx)])
    x_box = torch.tensor([b_val, h_val, float(box_idx)])

    val_rect = bench(x_rect)
    val_box = bench(x_box)

    pure_cost_rect = bench._COST_FACTOR["rect"] * (b_val * h_val)

    assert val_rect == pytest.approx(pure_cost_rect, rel=1e-5)  # rect: feasible, no penalty
    assert val_box > 1000.0  # box: penalty active -> heavily infeasible


def test_penalty_convention():
    assert CantileverSection._PENALTY == 1.0e5
    assert CantileverSection._CAP == 1.0e6

    b = CantileverSection()
    # absurd: min b, min h, ibeam (highest cost_factor + weakest section at
    # this footprint) -> huge stress + huge deflection violation.
    bad = b(torch.tensor([0.5, 0.5, float(b._SHAPES.index("ibeam"))]))
    assert bad == pytest.approx(CantileverSection._CAP)


def test_registry():
    b1 = get_benchmark("cantilever_section")
    b2 = get_benchmark("cantilever_shape")
    assert isinstance(b1, CantileverSection)
    assert isinstance(b2, CantileverSection)


def test_optimal_value_validity():
    """optimal_value() is a validity lower bound: any FEASIBLE point's
    penalized value must be >= optimal_value() (up to float32 tensor
    precision)."""
    bench = CantileverSection()
    assert bench.optimal_value() == pytest.approx(_VERIFIED_OPTIMAL, rel=1e-5)

    # the verified box-winner point itself achieves EQUALITY with optimal_value()
    box_idx = bench._SHAPES.index(_VERIFIED_WINNER)
    x = torch.tensor([_B_MIN, _BOX_H, float(box_idx)])
    val = bench(x)
    assert val >= bench.optimal_value() - 1e-3
    assert val == pytest.approx(_VERIFIED_OPTIMAL, rel=1e-4)

    # a generic feasible point for another shape must also be >= optimal_value()
    x2 = torch.tensor([3.0, 15.0, float(bench._SHAPES.index("ellipse"))])
    val2 = bench(x2)
    assert val2 >= bench.optimal_value() - 1e-6
