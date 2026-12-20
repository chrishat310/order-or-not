"""Tests for the fully-mixed (int + continuous + categorical) pressure-vessel
head-TYPE benchmark.

Verifies: the canonical Sandgren/Kannan-Kramer/Yang(2013) hemispherical
anchor reproduces the literature optimum 6059.714335 via the shared
`_physics` helper AND via `__call__` at the nearest gauge point
(Ts_idx=13, Th_idx=7), the search space is genuinely mixed (integer Ts_idx/
Th_idx, continuous R/L, categorical head), the categorical head both
re-scales the objective (forming-factor ordering, at a shared-feasible
geometry) and changes the feasible region (a geometry feasible for one head
can be infeasible for a stricter head), the penalty convention matches the
other nominal-categorical cells (capped at `_CAP`, weight `_PENALTY` == 1e5),
both registry keys resolve, and hemispherical is confirmed the global
optimum (validity gate f >= optimal_value()).

DIVERGENCE FROM AN EARLIER SPEC DRAFT (documented, not silently fixed): the
spec draft stated L's bound as continuous [10.0, 240.0]. The registered
`bocode.Engineering.PressureVessel.__init__` (which the draft claimed to
match) actually uses L in [10, 200] -- 240 is only the (deliberately
redundant/non-binding) g4 constraint threshold, not L's box bound. Using 240
as the box bound admits spurious feasible points cheaper than the literature
optimum 6059.714335 (verified: a continuous-relaxed SLSQP search with
L<=240 finds ~5804, and a gauge-snapped candidate at ~5850, both undercutting
the canonical anchor). With the corrected bound L in [10, 200], the
gauge-restricted (genuinely integer Ts_idx/Th_idx) global optimum matches
6059.714335 exactly, confirming hemispherical at Ts_idx=13, Th_idx=7 as the
TRUE global winner. NOTE (2026-07-29): the registered `pressure_vessel`
bocode benchmark's own `optimal` override was ALSO corrected to 6059.714335
by the verified-optima audit (catch #1) -- its earlier `optimal=5885.33`
was the continuous-thickness Gandomi (2011) literature value, unreachable
once Ts/Th are restricted to the 0.0625 gauge grid within this L<=200 box.
See `Test/scratch/pv_headtype_sweeps/` for the full verification.
"""

import math

import pytest
import torch

from mvbo.benchmarks.benchmark_registry import get_benchmark
from mvbo.benchmarks.synthetic import PressureVesselHeadType

# canonical Sandgren/Kannan-Kramer/Yang(2013) hemispherical anchor
_CANON_TS = 0.8125
_CANON_TH = 0.4375
_CANON_R = 42.098445595854923
_CANON_L = 176.636595842779192
_CANON_COST = 6059.714335
_CANON_TS_IDX = 13
_CANON_TH_IDX = 7


def test_canonical_anchor():
    """The canonical hemispherical anchor (Ts=0.8125, Th=0.4375,
    R=42.098445595854923, L=176.636595842779192) reproduces the literature
    optimum 6059.714335 (Yang 2013) exactly, with g1 (shell thickness) and
    g3 (volume) active/binding and g2 (head thickness), g4 (length) slack.
    """
    phys = PressureVesselHeadType._canonical_eval(_CANON_TS, _CANON_TH, _CANON_R, _CANON_L, "hemispherical")

    assert phys["cost"] == pytest.approx(_CANON_COST, abs=1e-3)
    assert phys["g"][0] == pytest.approx(0.0, abs=1e-6)   # g1 shell thickness active
    assert phys["g"][2] == pytest.approx(0.0, abs=1e-6)   # g3 volume active
    assert phys["g"][1] < -1e-3   # g2 head thickness slack
    assert phys["g"][3] < -1e-3   # g4 length slack

    # also reproduces through __call__ at the nearest gauge point
    bench = PressureVesselHeadType()
    x = torch.tensor([float(_CANON_TS_IDX), float(_CANON_TH_IDX), _CANON_R, _CANON_L, 0.0], dtype=torch.float64)
    assert _CANON_TS_IDX * bench._GAUGE == pytest.approx(_CANON_TS, abs=1e-9)
    assert _CANON_TH_IDX * bench._GAUGE == pytest.approx(_CANON_TH, abs=1e-9)
    val = bench(x)
    assert val == pytest.approx(_CANON_COST, abs=1e-2)


def test_search_space_contract():
    ss = PressureVesselHeadType().search_space
    assert ss.dim == 5
    assert ss.integer_dims == [0, 1]
    assert ss.continuous_dims == [2, 3]
    assert ss.categorical_dims == [4]
    assert ss.cat_cardinalities == [3]

    Ts_var, Th_var, R_var, L_var, head_var = ss.variables
    assert Ts_var.bounds == (1, 99)
    assert Th_var.bounds == (1, 99)
    assert R_var.bounds == (10.0, 200.0)
    # L's bound is (10.0, 200.0), NOT (10.0, 240.0) -- see module docstring
    # for the divergence-from-spec-draft writeup.
    assert L_var.bounds == (10.0, 200.0)
    assert head_var.categories == ["hemispherical", "ellipsoidal", "torispherical"]


def test_head_changes_objective():
    """At a fixed (Ts, Th, R, L) geometry that is feasible for ALL three
    heads (Ts=1.5, Th=2.0, R=50.0, L=150.0 -- verified feasible for the
    STRICTEST head, torispherical, hence for all), the penalized value
    equals the pure cost and orders strictly by the forming factor:
    torispherical (0.85) < ellipsoidal (0.92) < hemispherical (1.00).
    Unlike `CantileverSection`, forming[head] multiplies only the Th*R**2
    cost TERM (not the whole objective) while (Ts,Th,R,L) are held fixed
    across heads here, so this ordering is exact, not merely a
    cost-factor-invariant rescaling.
    """
    bench = PressureVesselHeadType()
    Ts, Th, R, L = 1.5, 2.0, 50.0, 150.0
    Ts_idx, Th_idx = round(Ts / bench._GAUGE), round(Th / bench._GAUGE)
    assert Ts_idx * bench._GAUGE == Ts and Th_idx * bench._GAUGE == Th  # exact gauge points

    values = {}
    for head_idx, head in enumerate(bench._HEADS):
        x = torch.tensor([float(Ts_idx), float(Th_idx), R, L, float(head_idx)])
        val = bench(x)
        pure_cost = (
            0.6224 * Ts * R * L
            + bench._FORMING[head] * 1.7781 * Th * R**2
            + 3.1661 * Ts**2 * L
            + 19.84 * Ts**2 * R
        )
        # rel=1e-5: torch.tensor(...) defaults to float32, so this is a
        # float32-vs-float64 precision floor, not a bug-catching tolerance.
        assert val == pytest.approx(pure_cost, rel=1e-5)  # no penalty active (feasible)
        values[head] = val

    assert values["torispherical"] < values["ellipsoidal"] < values["hemispherical"]


def test_head_changes_feasibility():
    """A geometry that is feasible for `hemispherical` but clearly infeasible
    (penalised) for `torispherical`: Ts=1.0, Th=0.75, R=50.0, L=110.0 (found
    by search over the search space). hemispherical's laxer head_factor
    (0.00954) and larger head_vol2 (4.18879) are satisfied there; the SAME
    geometry violates torispherical's stricter head_factor (0.03378, g2) AND
    its smaller head_vol2 (1.29440, g3) simultaneously. Demonstrates the
    categorical head genuinely changes the feasible region, not just the
    objective scale.
    """
    bench = PressureVesselHeadType()
    Ts, Th, R, L = 1.0, 0.75, 50.0, 110.0
    Ts_idx, Th_idx = round(Ts / bench._GAUGE), round(Th / bench._GAUGE)
    assert Ts_idx * bench._GAUGE == Ts and Th_idx * bench._GAUGE == Th

    hemi_idx = bench._HEADS.index("hemispherical")
    toris_idx = bench._HEADS.index("torispherical")

    x_hemi = torch.tensor([float(Ts_idx), float(Th_idx), R, L, float(hemi_idx)])
    x_toris = torch.tensor([float(Ts_idx), float(Th_idx), R, L, float(toris_idx)])

    val_hemi = bench(x_hemi)
    val_toris = bench(x_toris)

    pure_cost_hemi = (
        0.6224 * Ts * R * L + 1.00 * 1.7781 * Th * R**2 + 3.1661 * Ts**2 * L + 19.84 * Ts**2 * R
    )
    assert val_hemi == pytest.approx(pure_cost_hemi, rel=1e-5)  # hemispherical: feasible
    assert val_toris > 100000.0  # torispherical: heavily infeasible (g2 AND g3 violated)


def test_penalty_convention():
    assert PressureVesselHeadType._PENALTY == 1.0e5
    assert PressureVesselHeadType._CAP == 1.0e6

    b = PressureVesselHeadType()
    # absurd: thinnest gauges at the largest vessel envelope -> huge
    # thickness + volume violations for every head.
    bad = b(torch.tensor([1.0, 1.0, 200.0, 200.0, 0.0]))
    assert bad == pytest.approx(PressureVesselHeadType._CAP)


def test_registry():
    b1 = get_benchmark("pressure_vessel_headtype")
    b2 = get_benchmark("pv_headtype")
    assert isinstance(b1, PressureVesselHeadType)
    assert isinstance(b2, PressureVesselHeadType)


def test_optimal_value_validity():
    """optimal_value() is a validity lower bound: any FEASIBLE point's
    penalized value must be >= optimal_value(). hemispherical at the
    canonical anchor achieves EQUALITY (it IS the global optimum); a generic
    feasible point for a different head must exceed it.
    """
    bench = PressureVesselHeadType()
    assert bench.optimal_value() == pytest.approx(_CANON_COST, abs=1e-3)

    x_canon = torch.tensor(
        [float(_CANON_TS_IDX), float(_CANON_TH_IDX), _CANON_R, _CANON_L, 0.0], dtype=torch.float64
    )
    val_canon = bench(x_canon)
    assert val_canon >= bench.optimal_value() - 1e-2

    # a generic feasible point for a different head must also be >= optimal_value()
    Ts, Th, R, L = 1.5, 2.0, 50.0, 150.0
    Ts_idx, Th_idx = round(Ts / bench._GAUGE), round(Th / bench._GAUGE)
    ellip_idx = bench._HEADS.index("ellipsoidal")
    x2 = torch.tensor([float(Ts_idx), float(Th_idx), R, L, float(ellip_idx)])
    val2 = bench(x2)
    assert val2 >= bench.optimal_value() - 1e-6
