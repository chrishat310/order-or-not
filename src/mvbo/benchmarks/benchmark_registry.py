"""Unified benchmark registry.

This module is the central entry-point for benchmark lookup and source routing.

Sources and what they contain
------------------------------
synthetic    Pure-Python synthetic functions (Branin, Ackley, StyblinskiTang, …).
cocabo       CoCaBO-originated mixed-variable benchmarks (Ackley5Mixed, CrossedBarrel, …).
bbob         BBOB-mixint live problems via bocode (require ``pip install '.[engineering]'``).
engineering  Engineering design problems via bocode (GearTrain, PressureVessel, …).
engibench    EngiBench-backed problems (empty until wired up).
hpo          Live cross-validated HPO on OpenML (require ``pip install '.[hpo]'``).
hpobench     HPOBench tabular surrogates (require ``pip install '.[hpobench]'``).
"""

from __future__ import annotations

from typing import Callable

from mvbo.benchmarks.benchmark_definitions import (
    Ackley5Mixed,
    BBOBMixint10DBenchmark,
    BaseBenchmark,
    CoCaBOFun3CBenchmark,
    CrossedBarrelBenchmark,
    JanetGoldstein,
    JanetShekel,
    PestControlBenchmark,
    Rosenbrock5Mixed,
    SFUCategoricalBenchmark,
    SVMBenchmark,
    XGBoostBenchmark,
)
from mvbo.benchmarks.synthetic import (
    BraninLVGP,
    BraninWithCategoricals,
    CantileverSection,
    CoCaBOFunc2C,
    CoCaBOFunc3C,
    GoldsteinLVGP,
    HartmannCategorical,
    MixedAckley,
    PressureVesselHeadType,
    SpringMaterial,
    StyblinskiTang,
    WeldedBeamCategorical,
)

_DEFAULT_SOURCE_ORDER = [
    "synthetic", "cocabo", "combinatorial", "bbob", "engineering", "engibench", "hpo", "hpobench"
]


# ---------------------------------------------------------------------------
# Helpers used by cocabo legacy benchmarks (bocode_benchmarks internal module)
# ---------------------------------------------------------------------------

def _load_bocode_module():
    from mvbo.benchmarks import bocode_benchmarks as bb
    return bb


def _select_cocabo_fun3c_problem():
    bb = _load_bocode_module()

    # Prefer a 5D mixed-integer BBOB problem with 3 discrete dims from f3 if present.
    candidates = [p for p in bb.bbob_5dim_problems if p.dim == 5 and len(p.disc_idxs) == 3]
    for marker in ("_f003_", "_f03_", "_f3_", "f3"):
        for p in candidates:
            if marker in p.name.lower():
                return p

    if candidates:
        return candidates[0]

    # Last-resort fallback keeps the request runnable if the BBOB suite is unavailable.
    return bb.cocabo_ackley5_mixed


def _select_bbob_mixint_10d_problem():
    bb = _load_bocode_module()
    if not bb.bbob_10dim_problems:
        raise ValueError("No 10D BBOB mixint problems are available.")

    # Prefer f3 instances if present, otherwise use the first available 10D task.
    for p in bb.bbob_10dim_problems:
        if "f3" in p.name.lower() or "f003" in p.name.lower():
            return p
    return bb.bbob_10dim_problems[0]


# ---------------------------------------------------------------------------
# Engineering factories (all via bocode PyPI package)
# ---------------------------------------------------------------------------

def _make_gear_train_benchmark():
    from mvbo.benchmarks.bocode_adapter import make_bocode_engineering
    return make_bocode_engineering("GearTrain", integer_dims=[0, 1, 2, 3], optimal=2.7009e-12)


def _make_pressure_vessel_benchmark():
    from mvbo.benchmarks.bocode_adapter import make_bocode_engineering
    # Gandomi 2011 / Kannan-Kramer: Ts (x0), Th (x1) are integer MULTIPLES of 0.0625
    # (available steel-plate thicknesses, 1..99 x 0.0625); R (x2), L (x3) continuous.
    # BoCode relaxes Ts,Th to continuous [0.0625, 6.1875]; restore the grid -> genuinely
    # mixed-variable (uniform-grid discrete via the integer-index mechanism).
    # optimal=6059.714335 is the CERTIFIED grid anchor (verified-optima audit
    # 2026-07-29, catch #1). The Gandomi (2011) continuous-thickness literature
    # value 5885.33 sits at Ts*≈0.7782 -- off the 0.0625 gauge grid; snapping Ts to
    # the nearest on-grid gauge (Ts=0.75) forces L≈221, which violates this box's
    # L<=200 bound (infeasible), so 5885.33 is not reachable on this search space.
    _grid = [0.0625 * k for k in range(1, 100)]
    return make_bocode_engineering(
        "PressureVessel", optimal=6059.714335,
        discrete_values={0: _grid, 1: _grid},
    )


def _make_welded_beam_benchmark():
    # bocode keeps WeldedBeam under BoTorch (multi-objective; first objective
    # is cost). This wraps botorch's multi_objective.WeldedBeam, which implements
    # the PYMOO welded-beam variant (halved polar moment J, buckling constant
    # 64746.022), NOT the Coello & Montes (2002) formulation -- Coello's cited
    # optimum 1.7249 is unattainable here (its x* violates this variant's tau
    # constraint). Certified continuous optimum = 2.380956 at (0.2444, 6.2175,
    # 8.2915, 0.2444) (verified-optima audit 2026-07-29, catch #6).
    from mvbo.benchmarks.bocode_adapter import make_bocode_botorch
    return make_bocode_botorch("WeldedBeam", optimal=2.380956)


def _make_welded_beam_mixed_benchmark():
    # SAME WeldedBeam objective + constraints, but the two weld dims (h=x0, l=x1)
    # are reparameterised onto Janet/Mixed-Integer-BO's fine 0.0065 grid (h: 750
    # levels over [0.125,5.0]; l: 1523 over [0.1,10.0]); t=x2, b=x3 stay continuous.
    # This is the "mixed-integer in name, continuous in behaviour" control: K is so
    # large that rho = Delta/lengthscale << 1, so it should track the continuous
    # welded_beam. Demonstrates that discreteness is set by cardinality, not the label.
    # optimal=2.380956 is the continuous-reference anchor (same pymoo-variant
    # object as welded_beam, catch #6); this cell's own certified grid-best is
    # 2.3876357 (eps=+0.00668 above the continuous anchor), recorded in
    # verified_optima.json -- frozen targets use that grid-best value.
    from mvbo.benchmarks.bocode_adapter import make_bocode_botorch
    _h_grid = [0.125 + 0.0065 * k for k in range(750)]   # 0.125 .. 4.9935
    _l_grid = [0.1 + 0.0065 * k for k in range(1523)]     # 0.1   .. 9.993
    return make_bocode_botorch(
        "WeldedBeam", optimal=2.380956,
        discrete_values={0: _h_grid, 1: _l_grid},
    )


def _make_welded_beam_k_benchmark(k: int):
    """welded_beam K-ladder — Experiment #1 (controlled cardinality sweep, Q2).

    SAME WeldedBeam objective + 4 constraints as welded_beam / welded_beam_mixed, but
    the two weld dims (h=x0, l=x1) sit on a uniform K-LEVEL grid (t=x2, b=x3 continuous).
    Sweeping K∈{2,4,8,16} dials Δ (grid spacing) at fixed landscape, so ρ_f=Δ/ℓ_f rises
    as K falls → the discretised dims should LOCK/decouple at low K and track the
    continuous welded_beam at high K. The two existing trio members bracket the ladder:
    continuous welded_beam (K→∞ control) and welded_beam_mixed (K=750/1523, ρ_f≪1).

    Same pymoo-variant wrapped botorch object as welded_beam / welded_beam_mixed
    (verified-optima audit 2026-07-29, catch #6): optimal=2.380956, not Coello's
    1.7249.
    """
    from mvbo.benchmarks.bocode_adapter import make_bocode_botorch
    _eps = 1e-4  # keep top endpoint strictly inside bounds (botorch validates X∈[lo,hi])

    def _grid(lo: float, hi: float) -> list[float]:
        if k == 1:
            return [0.5 * (lo + hi)]
        return [lo + (hi - lo - _eps) * i / (k - 1) for i in range(k)]

    return make_bocode_botorch(
        "WeldedBeam", optimal=2.380956,
        discrete_values={0: _grid(0.125, 5.0), 1: _grid(0.1, 10.0)},
    )


def _make_reinforced_concrete_beam_benchmark():
    # Gandomi-Yang-Alavi (2011) RCB is genuinely MIXED: As (dim0) is DISCRETE — the
    # standardized reinforcing-bar areas (Table 10, ~77 values); b (dim1, bounds [28,40])
    # is INTEGER; h (dim2, [5,10]) is continuous. BoCode ships it fully continuous;
    # restore the discreteness here. NB: BoCode's objective/constraints may differ from
    # the paper (coeff 7.35 vs 7.375; possible b/h role swap) — that faithfulness issue
    # is flagged separately (verify against the PDF), NOT fixed from OCR.
    from mvbo.benchmarks.bocode_adapter import make_bocode_engineering
    _as_table = [0.2, 0.31, 0.4, 0.44, 0.6, 0.62, 0.79, 0.8, 0.88, 0.93, 1.0, 1.2, 1.24,
                 1.32, 1.4, 1.55, 1.58, 1.6, 1.76, 1.8, 1.86, 2.0, 2.17, 2.2, 2.37, 2.4,
                 2.48, 2.6, 2.64, 2.79, 2.8, 3.0, 3.08, 3.1, 3.16, 3.41, 3.52, 3.6, 3.72,
                 3.95, 3.96, 4.0, 4.03, 4.2, 4.34, 4.4, 4.65, 4.74, 4.8, 4.84, 5.0, 5.28,
                 5.4, 5.53, 5.72, 6.0, 6.16, 6.32, 6.6, 7.11, 7.2, 7.8, 7.9, 8.0, 8.4,
                 8.69, 9.0, 9.48, 10.27, 11.0, 11.06, 11.85, 12.0, 13.0, 14.0, 15.0]
    return make_bocode_engineering(
        "ReinforcedConcreteBeam", optimal=359.2080,
        discrete_values={0: _as_table}, integer_dims=[1],
    )


def _make_compression_spring_benchmark():
    # Belegundu (1982) / Coello & Montes (2002):
    # 3 vars: x0 wire diameter (cont 0.05-1.0), x1 mean coil diameter
    # (cont 0.25-1.3), x2 number of active coils (INTEGER 2-15).
    # Best known feasible cost ≈ 0.012665 is the CONTINUOUS-N literature optimum;
    # with N restricted to the integer grid {2..15} the certified optimum is
    # 0.0128263 (verified-optima audit 2026-07-29, catch #2).
    from mvbo.benchmarks.bocode_adapter import make_bocode_engineering
    return make_bocode_engineering(
        "CompressionSpring", integer_dims=[2], optimal=0.0128263,
    )


def _make_speed_reducer_benchmark():
    # Golinski's gearbox (Mezura-Montes & Coello 2005):
    # 7 vars; x2 = number of teeth on pinion (INTEGER 17-28); rest continuous.
    # Best known feasible cost ≈ 2994.471066.
    # NOTE (2026-07-17): this wraps bocode's Engineering.SpeedReducer, which is
    # a NON-canonical variant -- 9 constraints (drops g10, g11) and 1.69e6 in
    # g5 (should be 16.9e6). Its true feasible optimum is ~2885, NOT 2994.47. Use
    # "speed_reducer_canonical" (SpeedReducerCanonical, native 11-constraint
    # implementation) for a benchmark whose stated optimum is SLSQP-verified.
    from mvbo.benchmarks.bocode_adapter import make_bocode_engineering
    return make_bocode_engineering(
        "SpeedReducer", integer_dims=[2], optimal=2994.471066,
    )


def _make_speed_reducer_canonical_benchmark():
    # Native, from-scratch canonical (11-constraint) Golinski gearbox -- see
    # mvbo.benchmarks.speed_reducer_canonical.SpeedReducerCanonical for the
    # full derivation + SLSQP verification. Independent of bocode.
    from mvbo.benchmarks.speed_reducer_canonical import SpeedReducerCanonical
    return SpeedReducerCanonical()


def _make_heat_exchanger_benchmark():
    # Babaei (2013) heat-exchanger network: 8 continuous design variables,
    # 6 inequality constraints. Continuous-only in BoCode (no integer dims).
    # Included as a high-dim continuous engineering benchmark for diversity;
    # NOT strictly mixed-int.
    from mvbo.benchmarks.bocode_adapter import make_bocode_engineering
    return make_bocode_engineering("HeatExchanger")


def _make_car_side_impact_benchmark():
    # Jin et al. (2001) side-impact crashworthiness: 7 continuous vars
    # (sheet-metal thicknesses + materials). Continuous-only in BoCode (the
    # mixed-int "thickness gauges" version requires manual ordinal snapping
    # which BoCode does not enforce). Included for engineering diversity.
    from mvbo.benchmarks.bocode_adapter import make_bocode_engineering
    return make_bocode_engineering("CarSideImpact")


# ---------------------------------------------------------------------------
# T9 additions — engineering benchmark expansion (Tier 1 / Tier 2 BoCode)
# ---------------------------------------------------------------------------

def _make_cantilever_beam_benchmark():
    # Cheng & Li (1998) cantilever beam (10D mixed-int):
    # x0..x4 = 5 ORDINAL height levels [1,5] (int), x5..x9 = 5 width spans
    # [30,65] (cont). Constrained (stress + deflection bounds across the
    # 5 beam segments). The closest BoCode replica of the welded_beam-shape
    # corner-optimum geometry; Tier 1 priority for the failure-mode pool.
    import torch
    import bocode
    from mvbo.benchmarks.bocode_adapter import _BocodeAdapter

    class _CantileverBeamFixed(bocode.Engineering.CantileverBeam):
        """CantileverBeam with the upstream constraint-#5 (tip-deflection) bug fixed.

        BoCode's constraint 5 was design-INDEPENDENT (a constant ~9.7e7 -> 0% feasible):
        ``E = 2 * 107`` (=214; should be 2e7) AND the section properties were dropped
        (it divided by L instead of the segment moment of inertia). Restore the proper
        Euler-Bernoulli stepped-cantilever deflection: delta = (P L^3 / 3E) * sum_i k_i/I_i
        with I_i = b_i h_i^3 / 12 (width b_i = x_i, height h_i = x_{5+i}) and cumulative-arm
        coefficients k = [61,37,19,7,1] (segment 1=fixed-end -> 5=tip). E = 2e7 N/cm^2.
        Restores a real feasible region (~0.5%). See docs/diagnostic_findings.md.
        """

        def _evaluate_implementation(self, X, scaling=False):
            if scaling:
                X = super().scale(X)
            n = X.size(0)
            gx = torch.zeros((n, self.num_constraints))
            x1, x2, x3, x4, x5 = X[:, 0], X[:, 1], X[:, 2], X[:, 3], X[:, 4]
            x6, x7, x8, x9, x10 = X[:, 5], X[:, 6], X[:, 7], X[:, 8], X[:, 9]
            P, E, L = 50000, 2e7, 100
            fx = -(x1 * x6 * L + x2 * x7 * L + x3 * x8 * L + x4 * x9 * L + x5 * x10 * L)
            fx = fx.reshape(n, self.num_objectives)
            gx[:, 0] = 600 * P / (x5 * x10 * x10) - 14000
            gx[:, 1] = 6 * P * (L * 2) / (x4 * x9 * x9) - 14000
            gx[:, 2] = 6 * P * (L * 3) / (x3 * x8 * x8) - 14000
            gx[:, 3] = 6 * P * (L * 4) / (x2 * x7 * x7) - 14000
            gx[:, 4] = 6 * P * (L * 5) / (x1 * x6 * x6) - 14000
            I1 = x1 * x6**3 / 12; I2 = x2 * x7**3 / 12; I3 = x3 * x8**3 / 12
            I4 = x4 * x9**3 / 12; I5 = x5 * x10**3 / 12
            gx[:, 5] = P * L**3 / (3 * E) * (61 / I1 + 37 / I2 + 19 / I3 + 7 / I4 + 1 / I5) - 2.7
            gx[:, 6] = x10 / x5 - 20
            gx[:, 7] = x9 / x4 - 20
            gx[:, 8] = x8 / x3 - 20
            gx[:, 9] = x7 / x2 - 20
            gx[:, 10] = x6 / x1 - 20
            return gx, fx

    # x0..x4 = 5 ORDINAL height levels [1,5] (integer); x5..x9 = 5 width spans (cont).
    return _BocodeAdapter(_CantileverBeamFixed(), integer_dims=[0, 1, 2, 3, 4], negate=True)


def _make_euler_bernoulli_beam_bending_benchmark():
    # Euler-Bernoulli beam bending: 3 continuous design vars in [0,1]. The
    # objective PL^3/(3ES^2 I) + alpha*L*S is strictly positive; the certified
    # minimisation optimum is +1286.9662 (verified-optima audit 2026-07-29,
    # catch #3). A prior version of this override carried -1287.385, which is
    # bocode's internally-negated value passed straight through the override --
    # the override is returned VERBATIM by `_BocodeAdapter.optimal_value()` and
    # bypasses the adapter's negate flip, so a bocode-internal-convention number
    # here is simply wrong sign/scale, not an equivalent representation. Smooth,
    # low-dim — easy replication anchor used to validate that the engineering
    # pool's failure-mode signal is benchmark-specific, not an artifact of any
    # specific dimension or constraint count.
    from mvbo.benchmarks.bocode_adapter import make_bocode_engineering
    # Cuesta-Ramirez et al. (2022): x2 (moment of inertia I) is a CARDINAL variable —
    # an ordered set of 12 allowed values (BoCode ships it relaxed to continuous [0,1];
    # the set is in BoCode's source, commented out). Restore it as a discrete dim so
    # the problem is genuinely mixed-variable (x0,x1 continuous; x2 cardinal). The known
    # optimum x2*=0.380 is in the set.
    return make_bocode_engineering(
        "EulerBernoulliBeamBending", optimal=1286.9662,
        discrete_values={2: [0.080, 0.083, 0.086, 0.092, 0.133, 0.136,
                             0.138, 0.139, 0.360, 0.363, 0.369, 0.380]},
    )


def _make_clutch_brake_benchmark():
    # Multiple-disc clutch brake (mixed-integer, 5 vars / 8 inequality constraints).
    # Source = bocode CEC2020_p21 (Suganthan's official CEC2020-RW suite; orig.
    # Osyczka & Kundu 1995). bocode ships it CONTINUOUS with num_constraints
    # mislabeled 0; make_bocode_cec reads the real 8 inequalities from the 3-tuple
    # and we re-impose the discrete design: ri,ro,Z integer; t,F catalog.
    # VALIDATED 2026-06-10: adapter reproduces the published optimum mass=0.2352424579
    # at x*=(ri70,ro90,t1,F>=750,Z2) with constraints active (regret ~1e-9).
    from mvbo.benchmarks.bocode_adapter import make_bocode_cec
    return make_bocode_cec(
        "CEC2020_p21",
        integer_dims=[0, 1, 4],                                  # ri, ro, Z
        discrete_values={2: [1.0, 1.5, 2.0, 2.5, 3.0],           # t  (K=5)
                         3: list(range(600, 1001, 10))},         # F  (K=41)
        negate=True,                                             # minimise mass
        optimal=0.2352424579,
    )


def _make_truss_10d_benchmark():
    # 10-bar truss sizing (bocode Truss10D: dim=10, 14 constraints, weight objective,
    # continuous bounds [(0.1,35)]*10). Re-imposed as discrete catalog sizing: all 10
    # cross-sectional areas drawn from the 42-value AISC section catalog (in^2) -> all
    # ordinal (K=42). Ref: Rajeev & Krishnamoorthy (1992), J. Struct. Eng. 118(5).
    # [catalog VERIFY] optimum left unset (discrete optimum needs numerical recovery;
    # fixed-iteration / fixed-time ranking work without it).
    from mvbo.benchmarks.bocode_adapter import make_bocode_engineering
    _aisc42 = [1.62, 1.80, 1.99, 2.13, 2.38, 2.62, 2.63, 2.88, 2.93, 3.09,
               3.13, 3.38, 3.47, 3.55, 3.63, 3.84, 3.87, 3.88, 4.18, 4.22,
               4.49, 4.59, 4.80, 4.97, 5.12, 5.74, 7.22, 7.97, 11.50, 13.50,
               13.90, 14.20, 15.50, 16.00, 16.90, 18.80, 19.90, 22.00, 22.90,
               26.50, 30.00, 33.50]
    return make_bocode_engineering(
        "Truss10D", discrete_values={i: _aisc42 for i in range(10)},
    )


def _make_truss_25d_benchmark():
    # 25-bar truss sizing (bocode Truss25D: dim=25, 31 constraints; docstring
    # "discrete truss structures"; continuous bounds [(0.1,3.4)]*25). Re-imposed as a
    # 0.1-in^2 grid over [0.1,3.4] (K=34) on all 25 members; the grid matches the bocode
    # bounds exactly. Ref: Wu & Chow (1995), Comput. & Struct. 56(6). [VERIFY] optimum
    # unset. NB 25D x K=34 ordinal is heavy at the 20+200 budget -> stretch cell.
    from mvbo.benchmarks.bocode_adapter import make_bocode_engineering
    _grid = [round(0.1 * k, 2) for k in range(1, 35)]
    return make_bocode_engineering(
        "Truss25D", discrete_values={i: _grid for i in range(25)},
    )


def _make_keane_bump_benchmark():
    # Keane (1994) bump function: 18D continuous, two inequality constraints
    # (one product-of-sin, one sum-of-x). Multi-modal (32^18 candidate
    # local optima theoretically), constrained, high-dim — complements
    # heat_exchanger as a high-dim engineering test that's NOT a sharp-corner
    # design problem. Tier 2 (continuous-only).
    from mvbo.benchmarks.bocode_adapter import make_bocode_engineering
    return make_bocode_engineering("KeaneBump")


def _make_water_problem_benchmark():
    # Water resources network design (3 continuous flow rates / pipe
    # parameters; multi-objective in original literature, BoCode takes the
    # first objective). Small-scale constrained continuous — Tier 2 (small-d
    # diversity counterweight to the high-d KeaneBump).
    from mvbo.benchmarks.bocode_adapter import make_bocode_engineering
    return make_bocode_engineering("WaterProblem")


# ---------------------------------------------------------------------------
# BBOB-mixint live factories (via bocode)
# ---------------------------------------------------------------------------

def _make_bbob_factory(fn_id: int, dim: int) -> Callable[[], object]:
    """Build a registry factory for a specific BBOB-mixint (function, dim) pair."""
    def factory():
        from mvbo.benchmarks.bocode_adapter import make_bocode_bbob
        return make_bocode_bbob(fn_id=fn_id, dim=dim)
    factory.__name__ = f"_make_bbob_f{fn_id}_{dim}d"
    return factory


def _make_bbob_constrained_factory(fn_id: int, dim: int) -> Callable[[], object]:
    """Constrained twin of `_make_bbob_factory` — JCISE referee M1.3 control.

    Same (fn_id, dim) COCO bbob-mixint function as the existing unconstrained
    cell, with a synthetic ellipsoidal constraint folded through the IDENTICAL
    quadratic penalty protocol (w=1e6, clamped) every engineering cell uses.
    See `mvbo.benchmarks.bbob_mixint_constrained` for the full rationale.
    """
    def factory():
        from mvbo.benchmarks.bbob_mixint_constrained import BBOBMixintConstrained
        return BBOBMixintConstrained(fn_id=fn_id, dim=dim)
    factory.__name__ = f"_make_bbob_f{fn_id}_{dim}d_constrained"
    return factory


# ---------------------------------------------------------------------------
# Live HPO factories
# ---------------------------------------------------------------------------

def _make_hpo_factory(class_path: str) -> Callable[[], object]:
    """Lazy factory that imports the HPO class only when called."""
    def factory():
        from mvbo.benchmarks import hpo_benchmarks as hb
        cls = getattr(hb, class_path)
        return cls()
    factory.__name__ = f"_make_hpo_{class_path}"
    return factory


# ---------------------------------------------------------------------------
# HPOBench tabular factories
# ---------------------------------------------------------------------------

def _make_hpobench_factory(class_name: str, task_id: int) -> Callable[[], object]:
    def factory():
        from mvbo.benchmarks import hpobench_benchmarks as hb
        return getattr(hb, class_name)(task_id=task_id)
    factory.__name__ = f"_make_{class_name.lower()}_{task_id}"
    return factory


# ---------------------------------------------------------------------------
# Source dictionaries
# ---------------------------------------------------------------------------

_SYNTHETIC_FACTORIES: dict[str, Callable[[], object]] = {
    "branin_with_categoricals": BraninWithCategoricals,
    "branin_categorical":       BraninWithCategoricals,
    "branin_lvgp":              BraninLVGP,
    "goldstein_lvgp":           GoldsteinLVGP,
    "hartmann_categorical":     HartmannCategorical,
    "hartmann_cat":             HartmannCategorical,
    "cocabo_func2c":            CoCaBOFunc2C,
    "func2c":                   CoCaBOFunc2C,
    "cocabo_func3c":            CoCaBOFunc3C,
    "func3c":                   CoCaBOFunc3C,
    "mixed_ackley":             MixedAckley,
    "styblinski_tang":          StyblinskiTang,
    "styblinskitang":           StyblinskiTang,
    # Janet Qian ordinal cells (ordinal-increment expansion, 2026-07-07):
    # janet_goldstein = 1 cont + 1 int; janet_shekel = 2 int + 2 cont.
    "janet_goldstein":          JanetGoldstein,
    "janet_shekel":             JanetShekel,
}

_COCABO_FACTORIES: dict[str, Callable[[], object]] = {
    "ackley5_mixed":                Ackley5Mixed,
    "rosenbrock5_mixed":            Rosenbrock5Mixed,
    "crossed_barrel":               CrossedBarrelBenchmark,
    "crossed_barrel_dataset":       CrossedBarrelBenchmark,
    # Physically-faithful ORDINAL form: n/theta/r/t as ordered integer-index dims
    # (low cardinality 4/9/11/3) — the genuine low-card combinatorial test, and it
    # avoids the TabPFN categorical_features_indices pathway. See benchmark_definitions.
    "crossed_barrel_int":           lambda: CrossedBarrelBenchmark(ordinal=True),
    "svm":                          SVMBenchmark,
    "xgboost":                      XGBoostBenchmark,
    "cocabo_fun3c":                 CoCaBOFun3CBenchmark,
    "cocabo_fun3c_5d_3categorical": CoCaBOFun3CBenchmark,
    "bbob_mixint_10d":              BBOBMixint10DBenchmark,
    "bob_mixint_10d":               BBOBMixint10DBenchmark,
    "pest_control":      PestControlBenchmark,
    "cat_ackley_20d":    lambda: SFUCategoricalBenchmark("ackley",    n_dims=20, n_categories=4),
    "cat_rastrigin_20d": lambda: SFUCategoricalBenchmark("rastrigin", n_dims=20, n_categories=4),
    "cat_schwefel_20d":  lambda: SFUCategoricalBenchmark("schwefel",  n_dims=20, n_categories=4),
}

_BBOB_FACTORIES: dict[str, Callable[[], object]] = {
    "bbob_f1_5d":   _make_bbob_factory(fn_id=1,  dim=5),
    "bbob_f3_5d":   _make_bbob_factory(fn_id=3,  dim=5),
    "bbob_f15_5d":  _make_bbob_factory(fn_id=15, dim=5),
    "bbob_f1_10d":  _make_bbob_factory(fn_id=1,  dim=10),
    "bbob_f2_10d":  _make_bbob_factory(fn_id=2,  dim=10),
    "bbob_f3_10d":  _make_bbob_factory(fn_id=3,  dim=10),
    "bbob_f6_10d":  _make_bbob_factory(fn_id=6,  dim=10),
    "bbob_f8_10d":  _make_bbob_factory(fn_id=8,  dim=10),
    "bbob_f10_10d": _make_bbob_factory(fn_id=10, dim=10),
    "bbob_f12_10d": _make_bbob_factory(fn_id=12, dim=10),
    "bbob_f13_10d": _make_bbob_factory(fn_id=13, dim=10),
    "bbob_f15_10d": _make_bbob_factory(fn_id=15, dim=10),
    "bbob_f16_10d": _make_bbob_factory(fn_id=16, dim=10),
    "bbob_f19_10d": _make_bbob_factory(fn_id=19, dim=10),
    "bbob_f20_10d": _make_bbob_factory(fn_id=20, dim=10),
    "bbob_f21_10d": _make_bbob_factory(fn_id=21, dim=10),
    "bbob_f23_10d": _make_bbob_factory(fn_id=23, dim=10),
    "bbob_f24_10d": _make_bbob_factory(fn_id=24, dim=10),
    "bbob_f1_40d":  _make_bbob_factory(fn_id=1,  dim=40),
    "bbob_f3_40d":  _make_bbob_factory(fn_id=3,  dim=40),
    "bbob_f21_40d": _make_bbob_factory(fn_id=21, dim=40),
    # 10d group-spanning expansion (2026-06-10): one+ per BBOB group, fixed D=10
    # (8int/2cont each) -> a 15-cell CD suite f{1,2,3,6,8,10,12,13,15,16,19,20,21,23,24}.
    # f1/f2 separable-unimodal · f3 separable-multimodal · f6/f8 low-cond ·
    # f10/f12/f13 high-cond-unimodal · f15/f16/f19 multimodal-structured ·
    # f20/f21/f23/f24 multimodal-weak. (f21 Gallagher = instance-dependent peaks.)
    # (the f{2,6,8,10,12,13,16,19,20,21,23,24}_10d entries of this 15-cell suite
    #  are already defined in the f1-f24 10d block above; the duplicate block that
    #  the v3-migration rebase carried in from the stale base was removed 2026-07-21.)
    # Ordinal-increment expansion (2026-07-07): the remaining 9 BBOB functions
    # at 10d to complete the full 24-function suite (8int/2cont each).
    "bbob_f4_10d":  _make_bbob_factory(fn_id=4,  dim=10),
    "bbob_f5_10d":  _make_bbob_factory(fn_id=5,  dim=10),
    "bbob_f7_10d":  _make_bbob_factory(fn_id=7,  dim=10),
    "bbob_f9_10d":  _make_bbob_factory(fn_id=9,  dim=10),
    "bbob_f11_10d": _make_bbob_factory(fn_id=11, dim=10),
    "bbob_f14_10d": _make_bbob_factory(fn_id=14, dim=10),
    "bbob_f17_10d": _make_bbob_factory(fn_id=17, dim=10),
    "bbob_f18_10d": _make_bbob_factory(fn_id=18, dim=10),
    "bbob_f22_10d": _make_bbob_factory(fn_id=22, dim=10),
    # M1.3 (JCISE referee response) — constrained twins of the unconstrained
    # bbob_f{1,3,15}_10d headline cells, same penalty protocol every
    # engineering cell uses (w=1e6, clamped). Crosses tier x constrainedness
    # so the FM-GP margin can be read constrained-vs-unconstrained WITHIN the
    # synthetic tier. See mvbo.benchmarks.bbob_mixint_constrained.
    "bbob_f1_10d_constrained":  _make_bbob_constrained_factory(fn_id=1,  dim=10),
    "bbob_f3_10d_constrained":  _make_bbob_constrained_factory(fn_id=3,  dim=10),
    "bbob_f15_10d_constrained": _make_bbob_constrained_factory(fn_id=15, dim=10),
}

_ENGINEERING_FACTORIES: dict[str, Callable[[], object]] = {
    "gear_train":               _make_gear_train_benchmark,
    "geartrain":                _make_gear_train_benchmark,
    "pressure_vessel":          _make_pressure_vessel_benchmark,
    "pressurevessel":           _make_pressure_vessel_benchmark,
    # SAME Sandgren/Kannan-Kramer/Yang(2013) pressure-vessel objective (6059.714335
    # true optimum) extended with a NOMINAL-categorical head TYPE (hemispherical/
    # ellipsoidal/torispherical) that swaps the ASME BPVC VIII-1 head-thickness
    # factor (g2), the head enclosed-volume coefficient (g3), and a relative
    # forming-cost factor (objective) — fully-mixed int+cont+cat. Forming factor
    # + torispherical volume coefficient are declared proxies; head_factor/
    # head_vol2 are literature/ratio-derived, not invented.
    "pressure_vessel_headtype": PressureVesselHeadType,
    "pv_headtype":              PressureVesselHeadType,
    "welded_beam":              _make_welded_beam_benchmark,
    "weldedbeam":               _make_welded_beam_benchmark,
    # h,l on Janet's fine 0.0065 grid (750/1523 levels) — the high-cardinality
    # "discrete-in-name, continuous-in-behaviour" control; should track welded_beam.
    "welded_beam_mixed":        _make_welded_beam_mixed_benchmark,
    "welded_beam_k2":           lambda: _make_welded_beam_k_benchmark(2),
    "welded_beam_k4":           lambda: _make_welded_beam_k_benchmark(4),
    "welded_beam_k8":           lambda: _make_welded_beam_k_benchmark(8),
    "welded_beam_k16":          lambda: _make_welded_beam_k_benchmark(16),
    # genuine NOMINAL-categorical material variable (steel/aluminum/titanium) on
    # the same Coello & Montes objective — the mixed-CATEGORICAL welded-beam.
    "welded_beam_categorical":  WeldedBeamCategorical,
    "welded_beam_cat":          WeldedBeamCategorical,
    # genuine NOMINAL-categorical wire-material variable (hard_drawn/music/
    # chrome_vanadium/chrome_silicon) on the canonical Sandgren (1990)
    # mixed-discrete coil-spring objective — the coil-spring analogue of
    # welded_beam_categorical. NOT the same problem as compression_spring
    # (Belegundu/Coello continuous-wire spring, optimum ~0.012665) above.
    "spring_material":          SpringMaterial,
    "spring_mat":               SpringMaterial,
    # genuine NOMINAL-categorical cross-section-SHAPE variable (rect/ellipse/
    # box/ibeam) on a tip-loaded cantilever — swaps the FUNCTIONAL FORM of
    # A(b,h)/I(b,h) (nominal by construction), not just a material constant.
    # Textbook (Roark/Shigley) section properties; cost_factor a declared
    # proxy. Genre precedent: Roustant et al. 2020 / Saves et al. 2023
    # cross-section-categorical cantilever-beam examples.
    "cantilever_section":       CantileverSection,
    "cantilever_shape":         CantileverSection,
    "reinforced_concrete_beam": _make_reinforced_concrete_beam_benchmark,
    "concrete_beam":            _make_reinforced_concrete_beam_benchmark,
    "reinforcedconcretebeam":   _make_reinforced_concrete_beam_benchmark,
    # T7 additions — engineering catalog expansion
    "compression_spring":       _make_compression_spring_benchmark,
    "compressionspring":        _make_compression_spring_benchmark,
    "speed_reducer":            _make_speed_reducer_benchmark,
    "speedreducer":             _make_speed_reducer_benchmark,
    "speed_reducer_canonical":  _make_speed_reducer_canonical_benchmark,
    "heat_exchanger":           _make_heat_exchanger_benchmark,
    "heatexchanger":            _make_heat_exchanger_benchmark,
    "car_side_impact":          _make_car_side_impact_benchmark,
    "carsideimpact":            _make_car_side_impact_benchmark,
    # T9 additions — Tier 1 BoCode (cantilever_beam, euler_bernoulli_beam_bending)
    "cantilever_beam":              _make_cantilever_beam_benchmark,
    "cantileverbeam":               _make_cantilever_beam_benchmark,
    "euler_bernoulli_beam_bending": _make_euler_bernoulli_beam_bending_benchmark,
    "eulerbernoullibeambending":    _make_euler_bernoulli_beam_bending_benchmark,
    "euler_bernoulli":              _make_euler_bernoulli_beam_bending_benchmark,
    # T9 additions — Tier 2 BoCode (keane_bump, water_problem)
    "keane_bump":                   _make_keane_bump_benchmark,
    "keanebump":                    _make_keane_bump_benchmark,
    "water_problem":                _make_water_problem_benchmark,
    "waterproblem":                 _make_water_problem_benchmark,
    # Mechanical MINLP additions (CEC2020-RW via make_bocode_cec) — 2026-06-10
    "clutch_brake":                 _make_clutch_brake_benchmark,
    "multiple_disc_clutch_brake":   _make_clutch_brake_benchmark,
    # Discrete-catalog truss sizing (bocode-native, all-ordinal) — 2026-06-10
    "truss_10d":                    _make_truss_10d_benchmark,
    "truss_25d":                    _make_truss_25d_benchmark,
}

# ---------------------------------------------------------------------------
# Combinatorial factories (MCBO-backed). Only ackley_53d is wired here; the
# sibling combinatorial cells (pest_control/ackley_cat/rastrigin_cat/
# schwefel_cat) are out of scope and left unported.
# ---------------------------------------------------------------------------

def _make_mcbo_task(task_name: str, **kw):
    # Lazy: MCBO (+ gpytorch compat shim) only imported when a combinatorial cell is built.
    from mvbo.benchmarks.mcbo_task_benchmark import MCBOTaskBenchmark
    return MCBOTaskBenchmark(task_name, **kw)


_COMBINATORIAL_FACTORIES: dict[str, Callable[[], object]] = {
    # Mixed Ackley-53 (Wan et al. 2021, Casmopolitan): 50 binary nominal + 3
    # continuous. nominal_grid="onesided" is required for correctness on this
    # EVEN objective (see mcbo_task_benchmark.py) -- baked in from the start here.
    "ackley_53d": lambda: _make_mcbo_task(
        "ackley", num_dims=[50, 3], variable_type=["nominal", "num"],
        num_categories=[2] * 50, nominal_grid="onesided",
    ),
}

_ENGIBENCH_FACTORIES: dict[str, Callable[[], object]] = {}

_HPO_FACTORIES: dict[str, Callable[[], object]] = {
    "hpo_svm":  _make_hpo_factory("SVMOpenMLBenchmark"),
    "hpo_rf":   _make_hpo_factory("RandomForestOpenMLBenchmark"),
    "hpo_lgbm": _make_hpo_factory("LightGBMOpenMLBenchmark"),
    "hpo_xgb":  _make_hpo_factory("XGBoostOpenMLBenchmark"),
}

_HPOBENCH_FACTORIES: dict[str, Callable[[], object]] = {
    "hpobench_rf":  _make_hpobench_factory("HPOBenchRF",  task_id=31),
    "hpobench_svm": _make_hpobench_factory("HPOBenchSVM", task_id=31),
    "hpobench_xgb": _make_hpobench_factory("HPOBenchXGB", task_id=31),
}

_SOURCE_FACTORIES: dict[str, dict[str, Callable[[], object]]] = {
    "synthetic":     _SYNTHETIC_FACTORIES,
    "cocabo":        _COCABO_FACTORIES,
    "combinatorial": _COMBINATORIAL_FACTORIES,
    "bbob":          _BBOB_FACTORIES,
    "engineering":   _ENGINEERING_FACTORIES,
    "engibench":     _ENGIBENCH_FACTORIES,
    "hpo":           _HPO_FACTORIES,
    "hpobench":      _HPOBENCH_FACTORIES,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _instantiate_from_source(name: str, source_key: str):
    factories = _SOURCE_FACTORIES[source_key]
    if name not in factories:
        raise ValueError
    return factories[name]()


def list_available_benchmarks(source: str | None = None) -> list[str]:
    """List known benchmark names.

    Args:
        source: Optional source namespace: synthetic, cocabo, bbob, engineering,
            engibench, hpo, hpobench.

    Returns:
        Sorted benchmark name list for one source or all sources.
    """
    names: set[str] = set()

    if source is not None:
        source_key = source.lower()
        if source_key not in _SOURCE_FACTORIES:
            raise ValueError(
                f"Unknown benchmark source {source!r}. "
                f"Available: {sorted(_SOURCE_FACTORIES)}"
            )
        return sorted(_SOURCE_FACTORIES[source_key])

    for src in _DEFAULT_SOURCE_ORDER:
        try:
            names.update(list_available_benchmarks(src))
        except Exception:
            continue
    return sorted(names)


def get_benchmark(name: str, source: str | None = None):
    """Instantiate a benchmark by name.

    Args:
        name: Benchmark identifier.
        source: Optional source namespace. If omitted, tries all sources in
            priority order.

    Returns:
        Instantiated benchmark object exposing `search_space` and `__call__`.
    """
    if source is not None:
        source_key = source.lower()
        if source_key not in _SOURCE_FACTORIES:
            raise ValueError(
                f"Unknown benchmark source {source!r}. "
                f"Available: {sorted(_SOURCE_FACTORIES)}"
            )
        try:
            return _instantiate_from_source(name, source_key)
        except ValueError as exc:
            raise ValueError(
                f"Unknown benchmark {name!r} for source {source_key!r}."
            ) from exc

    for src in _DEFAULT_SOURCE_ORDER:
        try:
            return _instantiate_from_source(name, src)
        except ValueError:
            continue

    available = list_available_benchmarks()
    raise ValueError(f"Unknown benchmark {name!r}. Available: {available}")


__all__ = [
    "BaseBenchmark",
    "Ackley5Mixed",
    "Rosenbrock5Mixed",
    "SVMBenchmark",
    "XGBoostBenchmark",
    "CrossedBarrelBenchmark",
    "get_benchmark",
    "list_available_benchmarks",
]
