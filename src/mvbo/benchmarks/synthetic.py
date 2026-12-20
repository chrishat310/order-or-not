"""Mixed-variable synthetic benchmark functions.

All benchmarks assume minimisation (return the negative of maximisation objectives).
"""

from __future__ import annotations

import math

import torch

from mvbo.benchmarks.benchmark_definitions import BaseBenchmark
from mvbo.utils.search_space import MixedVariableSearchSpace, VariableDef


class BraninWithCategoricals(BaseBenchmark):
    """Branin function extended with categorical variables.

    The standard 2D Branin is augmented with a categorical variable that
    selects one of several additive offsets, creating a mixed-variable
    benchmark with a known structure.

    Continuous variables: x1 in [-5, 10], x2 in [0, 15]
    Categorical variable: c in {0, 1, 2} — selects from 3 problem variants

    Global minimum: ~0.397 (standard Branin) shifted by the categorical offset.
    """

    _OFFSETS = [0.0, 1.0, 2.5]  # additive penalty per category

    def __init__(self) -> None:
        self.search_space = MixedVariableSearchSpace(
            variables=[
                VariableDef("x1", "continuous", bounds=(-5.0, 10.0)),
                VariableDef("x2", "continuous", bounds=(0.0, 15.0)),
                VariableDef("category", "categorical", categories=["A", "B", "C"]),
            ]
        )
        self.n_evals = 0

    def __call__(self, x: torch.Tensor) -> float:
        """Evaluate the mixed-variable Branin at a single point.

        Args:
            x: (3,) tensor [x1, x2, cat_idx].

        Returns:
            Scalar objective value (minimisation).
        """
        x1, x2, c = float(x[0]), float(x[1]), int(round(float(x[2])))
        c = max(0, min(c, len(self._OFFSETS) - 1))

        a, b, cc, r, s, t = 1.0, 5.1 / (4 * math.pi**2), 5 / math.pi, 6.0, 10.0, 1 / (8 * math.pi)
        branin = a * (x2 - b * x1**2 + cc * x1 - r) ** 2 + s * (1 - t) * math.cos(x1) + s
        self.n_evals += 1
        return branin + self._OFFSETS[c]

    def optimal_value(self, category: int = 0) -> float:
        """Approximate global minimum for a given category."""
        return 0.397887 + self._OFFSETS[category]


class MixedAckley(BaseBenchmark):
    """Ackley function with a categorical variable controlling dimensionality offset.

    Continuous variables: x_i in [-32.768, 32.768] for i in 1..n_cont
    Categorical variable: c in {0, 1, 2, 3} — rescales the landscape

    Global minimum: 0 (at origin, for c=0).
    """

    def __init__(self, n_cont: int = 4) -> None:
        self.n_cont = n_cont
        self.search_space = MixedVariableSearchSpace(
            variables=[
                VariableDef(f"x{i}", "continuous", bounds=(-32.768, 32.768))
                for i in range(n_cont)
            ]
            + [
                VariableDef("scale_cat", "categorical", categories=["1x", "2x", "4x", "8x"]),
            ]
        )
        self._scales = [1.0, 2.0, 4.0, 8.0]
        self.n_evals = 0

    def __call__(self, x: torch.Tensor) -> float:
        """Evaluate at a single point.

        Args:
            x: (n_cont + 1,) tensor; last element is category index.

        Returns:
            Scalar objective value (minimisation).
        """
        cont = x[: self.n_cont]
        c = int(round(float(x[self.n_cont])))
        c = max(0, min(c, 3))
        scale = self._scales[c]
        z = cont * scale

        n = self.n_cont
        sum_sq = float((z**2).sum())
        sum_cos = float(torch.cos(2 * math.pi * z).sum())
        val = -20 * math.exp(-0.2 * math.sqrt(sum_sq / n)) - math.exp(sum_cos / n) + 20 + math.e
        self.n_evals += 1
        return val

    def optimal_value(self) -> float:
        # Ackley minimum is 0 at z = 0; reachable for any category since the
        # scale only multiplies x.
        return 0.0


class StyblinskiTang(BaseBenchmark):
    """Styblinski-Tang function with a categorical mode variable.

    n_cont continuous dims in [-5, 5], plus one 3-way categorical that adds a
    flat offset to the objective (0.0 / 10.0 / 25.0), making different modes
    have distinct optimal values so the BO must identify the best arm.

    Formula: f(x) = 0.5 * sum(xi^4 - 16*xi^2 + 5*xi) + offset[mode]
    Global minimum: approx -39.1662 * n_cont (mode A, offset=0) at xi approx -2.9035.
    """

    _OFFSETS = [0.0, 10.0, 25.0]

    def __init__(self, n_cont: int = 4) -> None:
        self.n_cont = n_cont
        self.search_space = MixedVariableSearchSpace(
            variables=[
                VariableDef(f"x{i}", "continuous", bounds=(-5.0, 5.0))
                for i in range(n_cont)
            ] + [
                VariableDef("mode", "categorical", categories=["A", "B", "C"]),
            ]
        )

    def __call__(self, x: torch.Tensor) -> float:
        cont = x[: self.n_cont]
        c = max(0, min(int(round(float(x[self.n_cont]))), len(self._OFFSETS) - 1))
        val = 0.5 * float((cont ** 4 - 16 * cont ** 2 + 5 * cont).sum())
        return val + self._OFFSETS[c]

    def optimal_value(self) -> float:
        return -39.16616 * self.n_cont + self._OFFSETS[0]


class WeldedBeamCategorical(BaseBenchmark):
    """Welded-beam design with a genuine NOMINAL-categorical material variable.

    The canonical Coello & Montes (2002) welded-beam cost-minimisation problem
    (continuous geometry h, l, t, b) extended with one unordered categorical
    `material` that swaps the elastic moduli, allowable stresses, and a relative
    material-cost factor. This makes the engineering side *mixed-categorical*
    (vs. the mixed-INTEGER `welded_beam_mixed`), completing the trio
    welded_beam (continuous) -> welded_beam_mixed (high-card ordinal) ->
    welded_beam_categorical (nominal categorical) on one objective.

    Variables (5):
        x0 = h (weld thickness)   continuous [0.125, 5.0]
        x1 = l (weld length)      continuous [0.1, 10.0]
        x2 = t (beam thickness)   continuous [0.1, 10.0]
        x3 = b (beam width)       continuous [0.125, 5.0]
        x4 = material             categorical {steel, aluminum, titanium}

    Objective (minimise fabrication cost):
        f = 1.10471 h^2 l + 0.04811 * cost_factor[m] * t b (14.0 + l)
    with five inequality constraints g(x) <= 0 (shear, bending, geometry,
    deflection, buckling) folded into a quadratic soft penalty matching the
    BoCode adapter convention: weight ``_PENALTY`` = 1e5 on the NORMALISED
    violation, with the penalised value capped at ``_CAP`` = 1e6. These are two
    distinct constants; this docstring previously gave the cap as the weight,
    and the paper inherited that conflation (since corrected).
    Ordering is invariant over weights 1e4--1e6, so no reported number depends
    on which is quoted -- but the printed claim must match the code.

    The STEEL arm reproduces the canonical welded_beam (best known cost ~1.7249).

    Material moduli (E, G) are standard physical constants; allowable stresses are
    derived transparently (yield / 1.2, with the canonical steel ratio for shear);
    `cost_factor` is a relative cost-per-volume design proxy. See `_MATERIALS`.
    VERIFY the cost proxy against a cited source before any cross-material
    *economic* claim — the *mechanical* (E, G, yield) values are standard.
    """

    # material -> (E psi, G psi, sigma_allow psi, tau_allow psi, cost_factor)
    #   E, G        : standard elastic moduli (physical constants, std tables).
    #   sigma_allow : yield / 1.2 (steel keeps the canonical Coello value 30000;
    #                 A36 yield 36 ksi -> 30; 6061-T6 40 ksi -> 33; Ti-6Al-4V 120 ksi -> 100).
    #   tau_allow   : 0.453 * sigma_allow (the canonical steel ratio 13600/30000).
    #   cost_factor : relative material cost per unit VOLUME (~ $/lb x density),
    #                 normalised to steel; order-of-magnitude DESIGN PROXY.
    # NOTE: lower-modulus aluminum is the STIFFNESS-limited material (buckling/
    # deflection bind first) despite higher yield; titanium is strong + costly.
    _MATERIALS: dict[str, tuple[float, float, float, float, float]] = {
        "steel":    (30.0e6, 12.0e6,  30000.0, 13600.0, 1.0),  # A36 / canonical Coello & Montes 2002
        "aluminum": (10.0e6, 3.80e6,  33000.0, 15000.0, 1.1),  # 6061-T6
        "titanium": (16.5e6, 6.20e6, 100000.0, 45000.0, 8.0),  # Ti-6Al-4V
    }
    _MAT_KEYS = list(_MATERIALS.keys())

    _P = 6000.0       # applied load (lb)
    _L = 14.0         # cantilever length (in)
    _DELTA_MAX = 0.25  # max tip deflection (in)
    _PENALTY = 1.0e5   # weight on NORMALISED (relative) constraint violation
    _CAP = 1.0e6       # cap penalised value (match BoCode adapter convention)

    def __init__(self) -> None:
        self.search_space = MixedVariableSearchSpace(
            variables=[
                VariableDef("h", "continuous", bounds=(0.125, 5.0)),
                VariableDef("l", "continuous", bounds=(0.1, 10.0)),
                VariableDef("t", "continuous", bounds=(0.1, 10.0)),
                VariableDef("b", "continuous", bounds=(0.125, 5.0)),
                VariableDef("material", "categorical", categories=self._MAT_KEYS),
            ]
        )
        self.n_evals = 0

    def __call__(self, x: torch.Tensor) -> float:
        eps = 1e-9
        h = max(float(x[0]), eps)
        l = max(float(x[1]), eps)
        t = max(float(x[2]), eps)
        b = max(float(x[3]), eps)
        m = self._MAT_KEYS[max(0, min(int(round(float(x[4]))), len(self._MAT_KEYS) - 1))]
        E, G, sigma_max, tau_max, cost_factor = self._MATERIALS[m]
        P, L = self._P, self._L

        # Cost (weld filler ~ fixed; bar cost scales with material)
        cost = 1.10471 * h * h * l + 0.04811 * cost_factor * t * b * (14.0 + l)

        # Shear stress
        tau_p = P / (math.sqrt(2.0) * h * l)
        M = P * (L + l / 2.0)
        R = math.sqrt(l * l / 4.0 + ((h + t) / 2.0) ** 2)
        J = 2.0 * (math.sqrt(2.0) * h * l * (l * l / 12.0 + ((h + t) / 2.0) ** 2))
        tau_pp = M * R / max(J, eps)
        tau = math.sqrt(max(tau_p ** 2 + 2.0 * tau_p * tau_pp * (l / (2.0 * R)) + tau_pp ** 2, 0.0))

        # Bending stress, deflection, buckling load
        sigma = 6.0 * P * L / (b * t * t)
        delta = 4.0 * P * L ** 3 / (E * t ** 3 * b)
        Pc = (4.013 * E * math.sqrt((t * t * b ** 6) / 36.0) / (L * L)) * (
            1.0 - (t / (2.0 * L)) * math.sqrt(E / (4.0 * G))
        )

        # Constraints g(x) <= 0 feasible, NORMALISED to relative violation so the
        # (constraint-active) optimum is not a numerical cliff. Buckling uses
        # (P - Pc)/P so a non-positive Pc reads as strongly infeasible.
        g = [
            tau / tau_max - 1.0,             # g1: shear
            sigma / sigma_max - 1.0,         # g2: bending
            (h - b) / 5.0,                   # g3: geometry h <= b (per bound range)
            delta / self._DELTA_MAX - 1.0,   # g4: deflection
            (P - Pc) / P,                    # g5: buckling
        ]
        violation = sum(max(gi, 0.0) ** 2 for gi in g)
        val = cost + self._PENALTY * violation
        self.n_evals += 1
        return float(min(val, self._CAP))

    def optimal_value(self) -> float:
        # Best-known feasible cost is the steel arm (Coello & Montes 2002).
        return 1.7249


# ---------------------------------------------------------------------------
# In-house implementations of published test functions (branin_lvgp,
# goldstein_lvgp, hartmann_cat, cocabo_func2c, cocabo_func3c).
# ---------------------------------------------------------------------------


class BraninLVGP(BaseBenchmark):
    """Branin-Hoo with one QUALITATIVE factor, per Zhang, Apley & Chen (2020).

    The exact mixed quantitative/qualitative Branin benchmark from
    "Bayesian Optimization for Materials Design with Mixed Quantitative and
    Qualitative Variables" (Sci. Rep. 10:4924, 2020; arXiv:1910.01688). The
    second Branin input x2 is *discretised* to four levels {0, 5, 10, 15} and
    presented as an UNORDERED categorical, even though the levels carry a hidden
    quantitative ordering. This is the canonical replication probe for whether a
    method (LVGP especially) recovers that latent ordering rather than treating
    the levels as interchangeable.

    Continuous: x1 in [-5, 10].
    Qualitative: x2 in {0, 5, 10, 15} (4 unordered levels).
    Global minimum: f(-2.62, x2=10) = 2.79118 (minimisation; best level is the
    interior level index 2). Paper protocol: 10 initial points + 30 iterations.
    """

    _LEVELS = [0.0, 5.0, 10.0, 15.0]

    def __init__(self) -> None:
        self.search_space = MixedVariableSearchSpace(
            variables=[
                VariableDef("x1", "continuous", bounds=(-5.0, 10.0)),
                VariableDef("x2", "categorical", categories=["0", "5", "10", "15"]),
            ]
        )
        self.n_evals = 0

    def __call__(self, x: torch.Tensor) -> float:
        x1 = float(x[0])
        c = max(0, min(int(round(float(x[1]))), len(self._LEVELS) - 1))
        x2 = self._LEVELS[c]

        a, b, cc, r, s, t = 1.0, 5.1 / (4 * math.pi**2), 5 / math.pi, 6.0, 10.0, 1 / (8 * math.pi)
        val = a * (x2 - b * x1**2 + cc * x1 - r) ** 2 + s * (1 - t) * math.cos(x1) + s
        self.n_evals += 1
        return val

    def optimal_value(self) -> float:
        return 2.79118


class GoldsteinLVGP(BaseBenchmark):
    """Goldstein-Price with one QUALITATIVE factor, per Zhang, Apley & Chen (2020).

    The exact mixed quantitative/qualitative Goldstein-Price benchmark from
    "Bayesian Optimization for Materials Design with Mixed Quantitative and
    Qualitative Variables" (Sci. Rep. 10:4924, 2020; arXiv:1910.01688). The
    second input x2 is discretised to five levels {-2, -1, 0, 1, 2} and presented
    as an UNORDERED categorical. The per-level optimum spread is enormous
    (3 at the best level vs ~7.7e4 at the worst), so the qualitative choice is
    highly consequential and non-separable — the ideal LVGP correctness probe.

    Continuous: x1 in [-2, 2].
    Qualitative: x2 in {-2, -1, 0, 1, 2} (5 unordered levels).
    Global minimum: f(0, x2=-1) = 3.0 (minimisation; best level is index 1).
    Paper protocol: 20 initial points + 30 iterations.
    """

    _LEVELS = [-2.0, -1.0, 0.0, 1.0, 2.0]

    def __init__(self) -> None:
        self.search_space = MixedVariableSearchSpace(
            variables=[
                VariableDef("x1", "continuous", bounds=(-2.0, 2.0)),
                VariableDef("x2", "categorical", categories=["-2", "-1", "0", "1", "2"]),
            ]
        )
        self.n_evals = 0

    def __call__(self, x: torch.Tensor) -> float:
        x1 = float(x[0])
        c = max(0, min(int(round(float(x[1]))), len(self._LEVELS) - 1))
        x2 = self._LEVELS[c]

        val = (
            1 + (x1 + x2 + 1) ** 2
            * (19 - 14 * x1 + 3 * x1**2 - 14 * x2 + 6 * x1 * x2 + 3 * x2**2)
        ) * (
            30 + (2 * x1 - 3 * x2) ** 2
            * (18 - 32 * x1 + 12 * x1**2 + 48 * x2 - 36 * x1 * x2 + 27 * x2**2)
        )
        self.n_evals += 1
        return float(val)

    def optimal_value(self) -> float:
        return 3.0


class HartmannCategorical(BaseBenchmark):
    """Hartmann-6 with two dimensions recast as UNORDERED qualitative factors.

    The standard 6-D Hartmann; dimensions 4 and 5 are discretised into a small
    set of levels presented as categoricals (same quantitative-to-qualitative
    recipe as the LVGP-paper Branin/Goldstein). The level sets include the
    optimum coordinates, so the discrete-constrained minimum equals the
    continuous one (−3.32237) and the categorical choice is consequential.

    Continuous: x0..x3 in [0, 1].
    Qualitative: x4 in {0.35, 0.257, 0.477, 0.312, 0.657} (K=5),
                 x5 in {0.150, 0.657, 0.512, 0.741} (K=4).
    Global minimum: f = −3.32237 (minimisation).
    """

    _ALPHA = (1.0, 1.2, 3.0, 3.2)
    _A = (
        (10.0, 3.0, 17.0, 3.5, 1.7, 8.0),
        (0.05, 10.0, 17.0, 0.1, 8.0, 14.0),
        (3.0, 3.5, 1.7, 10.0, 17.0, 8.0),
        (17.0, 8.0, 0.05, 10.0, 0.1, 14.0),
    )
    _P = (
        (0.1312, 0.1696, 0.5569, 0.0124, 0.8283, 0.5886),
        (0.2329, 0.4135, 0.8307, 0.3736, 0.1004, 0.9991),
        (0.2348, 0.1451, 0.3522, 0.2883, 0.3047, 0.6650),
        (0.4047, 0.8828, 0.8732, 0.5743, 0.1091, 0.0381),
    )
    _L4 = [0.35, 0.257, 0.477, 0.312, 0.657]
    _L5 = [0.150, 0.657, 0.512, 0.741]

    def __init__(self) -> None:
        self.search_space = MixedVariableSearchSpace(
            variables=[VariableDef(f"x{i}", "continuous", bounds=(0.0, 1.0)) for i in range(4)]
            + [
                VariableDef("x4", "categorical", categories=[str(v) for v in self._L4]),
                VariableDef("x5", "categorical", categories=[str(v) for v in self._L5]),
            ]
        )
        self.n_evals = 0

    def __call__(self, x: torch.Tensor) -> float:
        c4 = max(0, min(int(round(float(x[4]))), len(self._L4) - 1))
        c5 = max(0, min(int(round(float(x[5]))), len(self._L5) - 1))
        p = [float(x[0]), float(x[1]), float(x[2]), float(x[3]), self._L4[c4], self._L5[c5]]
        total = 0.0
        for i in range(4):
            inner = sum(self._A[i][j] * (p[j] - self._P[i][j]) ** 2 for j in range(6))
            total += self._ALPHA[i] * math.exp(-inner)
        self.n_evals += 1
        return -total  # minimisation; global minimum −3.32237

    def optimal_value(self) -> float:
        return -3.32237


def _cocabo_subs(x1: float, x2: float) -> tuple[float, float, float]:
    """The three CoCaBO sub-functions (Ru et al. 2020) at scaled coords, as in their code."""
    ros = (100.0 * (x2 - x1**2) ** 2 + (x1 - 1.0) ** 2) / 300.0
    six = ((4 - 2.1 * x1**2 + (x1**4) / 3) * x1**2 + x1 * x2 + (-4 + 4 * x2**2) * x2**2) / 10.0
    beale = (
        (1.5 - x1 + x1 * x2) ** 2 + (2.25 - x1 + x1 * x2**2) ** 2 + (2.625 - x1 + x1 * x2**3) ** 2
    ) / 50.0
    return ros, six, beale


class CoCaBOFunc2C(BaseBenchmark):
    """Genuine CoCaBO Func2C (Ru et al. 2020, ICML): 2 continuous + 2 categorical.

    Each categorical level selects a different 2-D sub-function (Rosenbrock /
    six-hump camel / Beale), so the categorical choice is NON-separable from the
    continuous optimisation — unlike additive-offset toy categoricals.

    Continuous: x0, x1 in [-1, 1] (scaled ×2 internally).
    Categorical: c0 in {ros, six, beale} (K=3); c1 in 5 levels (0→ros, 1→six,
                 else→beale), cardinality 5 per the CoCaBO suite. Minimisation.
    """

    def __init__(self) -> None:
        self.search_space = MixedVariableSearchSpace(
            variables=[
                VariableDef("x0", "continuous", bounds=(-1.0, 1.0)),
                VariableDef("x1", "continuous", bounds=(-1.0, 1.0)),
                VariableDef("c0", "categorical", categories=["0", "1", "2"]),
                VariableDef("c1", "categorical", categories=["0", "1", "2", "3", "4"]),
            ]
        )
        self.n_evals = 0

    def __call__(self, x: torch.Tensor) -> float:
        x1, x2 = float(x[0]) * 2, float(x[1]) * 2
        h1 = max(0, min(int(round(float(x[2]))), 2))
        h2 = max(0, min(int(round(float(x[3]))), 4))
        ros, six, beale = _cocabo_subs(x1, x2)
        f = (ros, six, beale)[h1]
        f += ros if h2 == 0 else six if h2 == 1 else beale
        self.n_evals += 1
        return float(f)


class CoCaBOFunc3C(BaseBenchmark):
    """Genuine CoCaBO Func3C (Ru et al. 2020, ICML): 2 continuous + 3 categorical.

    Continuous: x0, x1 in [-1, 1] (scaled ×2). Categorical: c0 (K=3), c1 (K=5),
    c2 (K=4). c2 selects 0→5·six, 1→2·ros, else→c2·beale. Minimisation.
    """

    def __init__(self) -> None:
        self.search_space = MixedVariableSearchSpace(
            variables=[
                VariableDef("x0", "continuous", bounds=(-1.0, 1.0)),
                VariableDef("x1", "continuous", bounds=(-1.0, 1.0)),
                VariableDef("c0", "categorical", categories=["0", "1", "2"]),
                VariableDef("c1", "categorical", categories=["0", "1", "2", "3", "4"]),
                VariableDef("c2", "categorical", categories=["0", "1", "2", "3"]),
            ]
        )
        self.n_evals = 0

    def __call__(self, x: torch.Tensor) -> float:
        x1, x2 = float(x[0]) * 2, float(x[1]) * 2
        h1 = max(0, min(int(round(float(x[2]))), 2))
        h2 = max(0, min(int(round(float(x[3]))), 4))
        h3 = max(0, min(int(round(float(x[4]))), 3))
        ros, six, beale = _cocabo_subs(x1, x2)
        f = (ros, six, beale)[h1]
        f += ros if h2 == 0 else six if h2 == 1 else beale
        f += 5 * six if h3 == 0 else 2 * ros if h3 == 1 else h3 * beale
        self.n_evals += 1
        return float(f)


class SpringMaterial(BaseBenchmark):
    """Coil compression spring design with a genuine NOMINAL-categorical wire material.

    The canonical Sandgren (1990) mixed-discrete helical-compression-spring
    cost-minimisation problem (continuous mean coil diameter D, integer
    active-coil count N, integer wire-gauge index into an 11-level standard
    wire catalog) extended with one unordered categorical `material` that
    swaps the diameter-dependent allowable torsional stress law
    tau_allow(d) = xi * S_ut(d), the shear modulus G, and a relative
    material-cost factor. This is the coil-spring analogue of
    `WeldedBeamCategorical`: same "swap the material, keep the geometry
    optimisation problem" construction, but on Sandgren's canonical
    wire-gauge-catalog spring instead of Coello & Montes's welded beam.

    NOT to be confused with the already-registered `compression_spring`
    (Belegundu 1982 / Coello & Montes 2002 3-variable continuous-wire
    tension/compression spring benchmark, optimum ~0.012665) — this is a
    structurally different, larger MINLP formulation (11-level wire-gauge
    catalog + 4-material categorical) with its own objective scale (~2.66).

    Variables (4):
        x0 = D      (mean coil diameter)        continuous [0.6, 3.0] in
        x1 = N      (active coils)               integer    [1, 70]
        x2 = d_idx  (wire-gauge catalog index)   integer    [0, 10] -> `_D_WIRE`
        x3 = material                            categorical {hard_drawn, music,
                                                               chrome_vanadium,
                                                               chrome_silicon}

    Objective (minimise a relative-cost-weighted wire volume — Shigley's
    *Mechanical Engineering Design*, 9th ed., Section 10-7 cost figure of
    merit):
        f = cost_rel[m] * pi^2 * D * d^2 * (N + 2) / 4
    with seven inequality constraints g(x) <= 0 (shear, free length, minimum
    wire diameter, outside diameter, spring index, preload deflection,
    working deflection) folded into a quadratic soft penalty on the
    NORMALISED (relative) violation, matching `WeldedBeamCategorical`'s
    convention (`_PENALTY` = 1e5, `_CAP` = 1e6).

    The wire-gauge catalog `_D_WIRE` (11 standard diameters, inches) and the
    full 7-constraint Wahl-factor formulation are the canonical Sandgren
    (1990) mixed-discrete spring design problem as circulated in the
    mixed-discrete-optimisation lineage (GAMS model library `spring.gms`,
    which cites Sandgren 1990).

    Material table `_MATERIALS`: (G psi, A kpsi*in^m, m, xi, cost_rel) per
    material, where the diameter-dependent ultimate tensile strength is
    S_ut(d) = A*1000 / d**m (A given in kpsi*in^m, converted to psi) and
    tau_allow(d) = xi * S_ut(d). G, A, m are handbook values from Shigley's
    *Mechanical Engineering Design* (9th ed.), Table 10-4 (A, m per material)
    and Table 10-5 (xi, the torsional elastic-limit fraction of S_ut, given
    per material as a RANGE, e.g. 45-55% for hard-drawn wire). Two
    DECLARED RULES fix a single deterministic number per material (neither is
    itself a Shigley number):
      - xi = the LOWER BOUND of the Table 10-5 range (the conservative end
        of the stated range).
      - G = the MIDPOINT of Shigley's diameter-banded G values for that wire
        (Table 10-5 lists G by diameter band for A227/A228; a single value
        for the others); we use one G per material, independent of d_idx,
        for benchmark simplicity.
    `cost_rel` is the "Relative Cost of Wire" column of Shigley Table 10-4
    verbatim (hard-drawn 1.0, music 2.6, chrome-vanadium 3.1, chrome-silicon
    4.0) — a HANDBOOK value, not a constructed proxy (this is the key
    provenance upgrade over `WeldedBeamCategorical`, whose cost_factor is a
    declared design proxy). No invented numbers: every constant traces to
    the Table 10-4/10-5 handbook values or a declared rule above; the gauge
    catalog and constraint set are the canonical Sandgren (1990)
    formulation.

    `optimal_value()` returns None (the `BaseBenchmark` default; see also
    `SVMBenchmark` / `hpo_benchmarks` for the same convention). The canonical
    fixed-material anchor (tau_allow = 189000 psi CONSTANT — not d-dependent
    — G = 11.5e6 psi, cost_rel = 1.0, at D=1.2230, N=9, d=0.283) gives the
    textbook best-known cost 2.6586, but that flat 189000 psi allowable is
    NOT realised by any of the 4 real materials' tau_allow(d) laws at that
    geometry (all four give a materially lower allowable stress there, so the
    anchor point is infeasible for every real material in `_MATERIALS`).
    Returning 2.6586 here would silently mis-scale simple regret against a
    target the benchmark can never reach; returning `float("nan")` would be
    worse, since `mvbo.utils.logging.log_final` / `log_iteration` only guard
    on `is not None` and would then compute a NaN regret instead of skipping
    it. `None` is the non-breaking, non-misleading choice. Use
    `_canonical_eval` (below) to reproduce the textbook anchor as a unit-test
    sanity check; the true 4-material conditional optimum is unknown until a
    conditional-optimum sweep is run.
    """

    # 11 standard wire diameters (inches), canonical Sandgren (1990) catalog.
    _D_WIRE = [0.207, 0.225, 0.244, 0.263, 0.283, 0.307, 0.331, 0.362, 0.394, 0.4375, 0.500]

    # material -> (G psi, A kpsi*in^m, m, xi, cost_rel). See class docstring
    # for provenance (Shigley 9th ed. Tables 10-4/10-5) and the two declared
    # rules (xi = range lower bound; G = diameter-band midpoint).
    _MATERIALS: dict[str, tuple[float, float, float, float, float]] = {
        "hard_drawn":      (11.5e6, 140.0, 0.190, 0.45, 1.0),   # ASTM A227
        "music":           (11.75e6, 201.0, 0.145, 0.45, 2.6),  # ASTM A228
        "chrome_vanadium": (11.2e6, 169.0, 0.168, 0.65, 3.1),   # ASTM A232
        "chrome_silicon":  (11.2e6, 202.0, 0.108, 0.65, 4.0),   # ASTM A401
    }
    _MAT_KEYS = list(_MATERIALS.keys())

    _F_MAX = 1000.0     # max operating force (lb)
    _F_P = 300.0        # preload force (lb)
    _L_MAX = 14.0       # max free length (in)
    _D_MIN = 0.2        # min wire diameter (in)
    _D_MAX = 3.0        # max outside coil diameter (in)
    _DELTA_PM = 6.0     # max preload deflection (in)
    _DELTA_W = 1.25     # required working deflection, preload -> F_max (in)

    _PENALTY = 1.0e5    # weight on NORMALISED (relative) constraint violation
    _CAP = 1.0e6        # cap penalised value (match BoCode adapter convention)

    def __init__(self) -> None:
        self.search_space = MixedVariableSearchSpace(
            variables=[
                VariableDef("D", "continuous", bounds=(0.6, 3.0)),
                VariableDef("N", "integer", bounds=(1, 70)),
                VariableDef("d_idx", "integer", bounds=(0, 10)),
                VariableDef("material", "categorical", categories=self._MAT_KEYS),
            ]
        )
        self.n_evals = 0

    @staticmethod
    def _tau_allow(d: float, A: float, m: float, xi: float) -> float:
        """Diameter-dependent torsional allowable stress tau_allow(d) = xi * S_ut(d),
        with S_ut(d) = A*1000 / d**m (A in kpsi*in^m, converted to psi)."""
        return xi * (A * 1000.0) / d ** m

    @staticmethod
    def _physics(D: float, N: float, d: float, G: float, tau_allow: float, cost_rel: float) -> dict:
        """Shared Sandgren (1990) coil-spring physics: cost + the 7-constraint list.

        Used identically by `__call__` (per-material `tau_allow(d)`, `G`,
        `cost_rel`) and by `_canonical_eval` (fixed canonical constants) — the
        SAME formulas, only the three material-dependent inputs differ.
        """
        eps = 1e-9
        D = max(D, eps)
        d = max(d, eps)
        N = max(N, eps)

        C = D / d
        Cf = (4.0 * C - 1.0) / (4.0 * C - 4.0) + 0.615 / C
        tau = 8.0 * Cf * SpringMaterial._F_MAX * D / (math.pi * d ** 3)
        Kr = G * d ** 4 / (8.0 * N * D ** 3)
        l_f = SpringMaterial._F_MAX / Kr + 1.05 * (N + 2) * d
        delta_p = SpringMaterial._F_P / Kr
        work_defl = (SpringMaterial._F_MAX - SpringMaterial._F_P) / Kr

        g = [
            tau / tau_allow - 1.0,                                          # g1: shear
            l_f / SpringMaterial._L_MAX - 1.0,                              # g2: free length
            (SpringMaterial._D_MIN - d) / SpringMaterial._D_MIN,            # g3: min wire dia
            (D + d) / SpringMaterial._D_MAX - 1.0,                          # g4: outside dia
            (3.0 - C) / 3.0,                                                # g5: spring index
            delta_p / SpringMaterial._DELTA_PM - 1.0,                       # g6: preload deflection
            (SpringMaterial._DELTA_W - work_defl) / SpringMaterial._DELTA_W,  # g7: working deflection
        ]
        cost = cost_rel * math.pi ** 2 * D * d ** 2 * (N + 2) / 4.0
        return {
            "C": C, "Cf": Cf, "tau": tau, "Kr": Kr, "l_f": l_f,
            "delta_p": delta_p, "work_defl": work_defl, "g": g, "cost": cost,
        }

    def __call__(self, x: torch.Tensor) -> float:
        eps = 1e-9
        D = max(float(x[0]), eps)
        N = max(int(round(float(x[1]))), 1)
        d_idx = max(0, min(int(round(float(x[2]))), len(self._D_WIRE) - 1))
        d = self._D_WIRE[d_idx]
        mat = self._MAT_KEYS[max(0, min(int(round(float(x[3]))), len(self._MAT_KEYS) - 1))]
        G, A, m_exp, xi, cost_rel = self._MATERIALS[mat]

        tau_allow = self._tau_allow(d, A, m_exp, xi)
        phys = self._physics(D, N, d, G, tau_allow, cost_rel)

        violation = sum(max(gi, 0.0) ** 2 for gi in phys["g"])
        val = phys["cost"] + self._PENALTY * violation
        self.n_evals += 1
        return float(min(val, self._CAP))

    @classmethod
    def _canonical_eval(cls, D: float, N: float, d: float) -> dict:
        """Test hook: evaluate the SAME physics (`_physics`) at Sandgren's
        canonical fixed-material anchor: tau_allow = 189000.0 psi CONSTANT
        (not d-dependent), G = 11.5e6 psi, cost_rel = 1.0. Reproduces the
        textbook best-known point D=1.2230, N=9, d=0.283 -> cost ~2.6586.
        NOT used by `optimal_value()` — see class docstring for why.
        """
        return cls._physics(D, N, d, G=11.5e6, tau_allow=189000.0, cost_rel=1.0)

    def optimal_value(self) -> float | None:
        # See class docstring: the canonical fixed-material anchor (2.6586,
        # tau_allow=189000/G=11.5e6/cost_rel=1.0) is infeasible for every one
        # of the 4 real materials' actual tau_allow(d) laws, so returning it
        # would silently mis-scale simple regret against an unreachable
        # target. The true 4-material conditional optimum is unknown.
        # Following the BaseBenchmark / SVMBenchmark / hpo_benchmarks
        # convention, return None so regret computation is cleanly skipped
        # (log_final/log_iteration only compute regret `if optimal_value is
        # not None`) rather than corrupted by a NaN.
        return None


class CantileverSection(BaseBenchmark):
    """Cantilever beam, tip load, with a genuine NOMINAL-categorical cross-section shape.

    A steel cantilever of length `L` under a fixed tip load `P` is sized by two
    continuous geometry variables (width `b`, height `h`) and one unordered
    categorical `shape` in {rect, ellipse, box, ibeam}. Unlike `WeldedBeamCategorical`
    / `SpringMaterial` (where the categorical swaps a MATERIAL constant inside a
    fixed formula), here `shape` swaps the FUNCTIONAL FORM of the cross-sectional
    area A(b,h) and second moment of area I(b,h) themselves — a NOMINAL-by-
    construction categorical (different governing equations per level, not a
    swapped coefficient). This is the third member of the
    welded_beam_categorical / spring_material / cantilever_section nominal-
    categorical trio, and the first where the categorical changes the
    KINEMATICS (section geometry), not a material property table.

    Variables (3):
        x0 = b     (section width)   continuous [0.5, 10.0] in
        x1 = h     (section height)  continuous [0.5, 20.0] in
        x2 = shape categorical {rect, ellipse, box, ibeam}

    Objective (minimise a relative-fabrication-cost-weighted cross-sectional area):
        cost = cost_factor[shape] * A(b, h, shape)
    with TWO inequality constraints g(x) <= 0 (root bending stress, tip
    deflection) folded into a quadratic soft penalty on the NORMALISED
    (relative) violation, matching `WeldedBeamCategorical` / `SpringMaterial`'s
    convention (`_PENALTY` = 1e5, `_CAP` = 1e6).

    Only stress + deflection — DELIBERATELY no slenderness (h/b) constraint:
    with just these two constraints the per-shape active sets are DIVERSE (box
    binds on STRESS, rect/ellipse/ibeam bind on DEFLECTION), which is the whole
    reason this cell exists. Adding a slenderness cap would make all four
    shapes bind on the SAME {deflection, slenderness} active set, re-introducing
    exactly `WeldedBeamCategorical`'s identical-active-set weakness that this
    cell is designed to FIX. The diverse active set is worth more than the
    cosmetic b-rail a slenderness cap would remove (see below).

    Fixed constants and their provenance:
        P = 1000.0 lb, L = 100.0 in  : DECLARED OPERATING POINT (a representative
            tip-loaded cantilever instance; not from a specific cited problem).
        E = 30.0e6 psi               : STANDARD steel elastic modulus (handbook).
        SIGMA_ALLOW = 30000.0 psi    : STANDARD steel allowable stress (handbook;
            matches the steel arm of `WeldedBeamCategorical`'s `_MATERIALS`).
        DELTA_MAX = 0.5 in           : DECLARED serviceability limit (design rule).
        WALL = 0.1 (`_WALL`)         : DECLARED IDEALISATION — wall/web/flange
            thickness as a FIXED FRACTION of the bounding-box dimension, so all
            four shapes share the SAME (b, h) design-variable space (no
            conditional dimensions per shape). Swept in the verification probe
            (see `Test/scratch/cantilever_section_sweeps/`).

    Per-shape section properties (`_section_props`) are TEXTBOOK formulas
    (thin/thick-wall beam-section properties as tabulated in Roark's Formulas
    for Stress and Strain / Shigley's Mechanical Engineering Design), not
    invented: solid rectangle and ellipse are exact; the hollow box and
    I-beam use the standard "outer minus inner rectangle" second-moment
    construction with wall thickness `t = WALL * min(b, h)` (box) or web/
    flange thicknesses `twb = WALL * b`, `tf = WALL * h` (I-beam). If a
    degenerate (b, h) makes the hollow cutout non-physical (2t >= min(b, h)),
    the inner void is clamped to 0 (i.e. the section degenerates to solid)
    rather than producing a negative area/I.

    `cost_factor` (`_COST_FACTOR`) is a DECLARED PROXY for relative fabrication
    cost per shape (rect 1.0, ellipse 1.35, box 2.6, ibeam 3.4; increasing with
    forming/welding complexity), normalised to solid rect = 1.0 — the
    cross-section-shape analogue of `WeldedBeamCategorical.cost_factor` /
    `SpringMaterial.cost_rel`. Because `cost_factor` MULTIPLIES the whole
    objective, the per-shape argmin geometry and active constraint set are
    cost_factor-INVARIANT (only the cross-shape cost RANKING depends on it) —
    the same property documented for `SpringMaterial.cost_rel`. Swept in the
    verification probe.

    Genre precedent for a cross-section-shape categorical on a cantilever
    (though not the source of these specific numbers): Roustant et al. (2020),
    "Group Kernels for Gaussian Process Metamodels with Categorical Inputs",
    SIAM/ASA J. Uncertainty Quantification, and Saves et al. (2023), "A mixed-
    categorical correlation kernel for Gaussian process", Neurocomputing, both
    use a cross-section-categorical cantilever-beam example in the mixed-
    categorical-kernel literature.

    Per-shape conditional optima at the shipped instance (P=1000, handbook
    cost factors), multistart-SLSQP-verified (see
    `Test/scratch/cantilever_section_sweeps/`):
        box     f* = 3.629362  (b*=0.5, h*=13.559)  active = {STRESS}
        rect    f* = 4.054801  (b*=0.5, h*= 8.110)  active = {DEFLECTION}
        ibeam   f* = 4.742674  (b*=0.5, h*= 9.964)  active = {DEFLECTION}
        ellipse f* = 5.128726  (b*=0.5, h*= 9.674)  active = {DEFLECTION}
    The active sets are DIVERSE across shapes — box is STRESS-limited (its
    thin hollow walls make it stress-critical before it is deflection-
    critical), while the solid/near-solid rect, ellipse and (relatively
    thin-walled) ibeam are DEFLECTION-limited. This per-level active-set
    diversity is exactly the property `WeldedBeamCategorical` lacks and the
    reason this cell exists (see the objective note above).

    `b` RAILS to its lower bound (b* = 0.5) for EVERY shape. This is CORRECT
    depth-efficiency mechanics, NOT a bug: a cantilever's bending resistance
    scales with h (linearly in A but with h**2 in the section modulus / h**3
    in I), so for fixed cross-sectional cost the section wants to be as DEEP
    and THIN as the box allows — b to its minimum, h taken up to whichever of
    stress or deflection binds first. Documented honestly as expected.

    `optimal_value()` returns the SLSQP-verified GLOBAL minimum across the 4
    shapes: the `box` shape at f* ~= 3.629362 (STRESS-limited), with `rect`
    the runner-up at 4.054801 (DEFLECTION-limited). There is no single
    tabulated literature optimum for this section-cantilever (documented
    honestly, per the `SpringMaterial` precedent of a verification-probe
    anchor rather than a fabricated literature target); the genre precedent
    is Roustant et al. 2020 / Saves et al. 2023 (above).

    Step-5 decision-flip finding: a load-P sweep shows the GLOBAL winner
    FLIP from `box` to `rect` at a crossover P* ~= 1906 lb — box wins for
    lighter loads (its stress-limited hollow section is the most area-
    efficient there), solid `rect` wins for heavier loads (once the load
    drives every shape deflection-critical, the shape with the most material
    per unit bounding box, i.e. solid rect, is most deflection-efficient).
    This is the cell's decision-relevance demonstration (parallel to
    `WeldedBeamCategorical`'s cost-factor crossover), and it is carried by
    the LOAD, not by a slenderness cap. See `_canonical_eval` for the
    diverse-active-set anchor and the probe for the crossover.
    """

    # shape -> relative fabrication cost factor (DECLARED PROXY, normalised to
    # solid rect = 1.0). See class docstring. Dict order fixes the categorical
    # encoding (index 0 = rect, ..., 3 = ibeam), matching the spec's
    # categories list ["rect", "ellipse", "box", "ibeam"].
    _COST_FACTOR: dict[str, float] = {
        "rect": 1.0,
        "ellipse": 1.35,
        "box": 2.6,
        "ibeam": 3.4,
    }
    _SHAPES = list(_COST_FACTOR.keys())

    _P = 1000.0            # tip load (lb) — declared operating point
    _L = 100.0             # cantilever length (in) — declared operating point
    _E = 30.0e6            # steel elastic modulus (psi) — standard
    _SIGMA_ALLOW = 30000.0  # steel allowable bending stress (psi) — standard
    _DELTA_MAX = 0.5       # max tip deflection (in) — declared serviceability limit
    _WALL = 0.1            # wall/web/flange thickness as a FRACTION of min(b,h)
                           # or of b/h — DECLARED IDEALISATION, see docstring.

    _PENALTY = 1.0e5       # weight on NORMALISED (relative) constraint violation
    _CAP = 1.0e6           # cap penalised value (match BoCode adapter convention)

    def __init__(self) -> None:
        self.search_space = MixedVariableSearchSpace(
            variables=[
                VariableDef("b", "continuous", bounds=(0.5, 10.0)),
                VariableDef("h", "continuous", bounds=(0.5, 20.0)),
                VariableDef("shape", "categorical", categories=self._SHAPES),
            ]
        )
        self.n_evals = 0

    @staticmethod
    def _section_props(b: float, h: float, shape: str, wall: float = _WALL) -> tuple[float, float]:
        """Nominal per-shape section properties A(b, h, shape), I(b, h, shape).

        TEXTBOOK (Roark / Shigley) section-property formulas — the FUNCTIONAL
        FORM differs by shape (nominal-by-construction), not just a constant.
        See class docstring for wall-thickness idealisation and the
        degenerate-cutout clamp.
        """
        eps = 1e-9
        b = max(b, eps)
        h = max(h, eps)

        if shape == "rect":
            A = b * h
            I = b * h ** 3 / 12.0
        elif shape == "ellipse":
            A = math.pi * b * h / 4.0
            I = math.pi * b * h ** 3 / 64.0
        elif shape == "box":
            t = wall * min(b, h)
            inner_b = max(b - 2.0 * t, 0.0)
            inner_h = max(h - 2.0 * t, 0.0)
            A = b * h - inner_b * inner_h
            I = (b * h ** 3 - inner_b * inner_h ** 3) / 12.0
        elif shape == "ibeam":
            twb = wall * b   # web thickness
            tf = wall * h    # flange thickness
            inner_w = max(b - twb, 0.0)
            inner_h = max(h - 2.0 * tf, 0.0)
            A = b * h - inner_w * inner_h
            I = (b * h ** 3 - inner_w * inner_h ** 3) / 12.0
        else:
            raise ValueError(f"unknown shape: {shape!r}")

        return max(A, eps), max(I, eps)

    @staticmethod
    def _physics(b: float, h: float, A: float, I: float, cost_factor: float) -> dict:
        """Shared beam physics on top of a given (A, I): cost + the 2-constraint
        list. Used identically by `__call__` (per-shape `A`, `I` from
        `_section_props`, per-shape `cost_factor`) and by `_canonical_eval` —
        the SAME formulas, only the shape-dependent section properties differ.

        TWO constraints only (root bending stress g1, tip deflection g2). There
        is DELIBERATELY no slenderness (h/b) constraint: a slenderness cap makes
        all four shapes bind on the same {deflection, slenderness} active set,
        which would re-introduce exactly `WeldedBeamCategorical`'s identical-
        active-set weakness that this cell exists to FIX. With only stress +
        deflection, the per-shape active sets are DIVERSE (box is stress-limited,
        rect/ellipse/ibeam are deflection-limited) — that diversity is the point
        of the cell (see class docstring).
        """
        eps = 1e-9
        b = max(b, eps)
        h = max(h, eps)
        c = h / 2.0  # extreme-fibre distance (same for all shapes)

        M = CantileverSection._P * CantileverSection._L
        sigma = M * c / I
        delta = CantileverSection._P * CantileverSection._L ** 3 / (3.0 * CantileverSection._E * I)
        Z = I / c

        g = [
            sigma / CantileverSection._SIGMA_ALLOW - 1.0,   # g1: bending stress
            delta / CantileverSection._DELTA_MAX - 1.0,     # g2: tip deflection
        ]
        cost = cost_factor * A
        return {"A": A, "I": I, "Z": Z, "sigma": sigma, "delta": delta, "g": g, "cost": cost}

    def __call__(self, x: torch.Tensor) -> float:
        eps = 1e-9
        b = max(float(x[0]), eps)
        h = max(float(x[1]), eps)
        shape = self._SHAPES[max(0, min(int(round(float(x[2]))), len(self._SHAPES) - 1))]

        A, I = self._section_props(b, h, shape)
        phys = self._physics(b, h, A, I, self._COST_FACTOR[shape])

        violation = sum(max(gi, 0.0) ** 2 for gi in phys["g"])
        val = phys["cost"] + self._PENALTY * violation
        self.n_evals += 1
        return float(min(val, self._CAP))

    @classmethod
    def _canonical_eval(cls, b: float, h: float, shape: str) -> dict:
        """Test hook: evaluate the SAME physics (`_physics`) at an arbitrary
        (b, h, shape), using the shipped shape's `cost_factor`. NOT a separate
        canonical constant set (unlike `SpringMaterial._canonical_eval`) — this
        cell has no flat "textbook fixed-shape" anchor to reproduce, since
        cross-section-shape-categorical cantilevers are a genre (Roustant 2020
        / Saves 2023), not a single tabulated benchmark instance. Used by the
        DIVERSE-active-set anchor (box's conditional optimum is stress-limited,
        rect's is deflection-limited — see class docstring).
        """
        A, I = cls._section_props(b, h, shape)
        return cls._physics(b, h, A, I, cls._COST_FACTOR[shape])

    def optimal_value(self) -> float:
        # SLSQP-VERIFIED global minimum across the 4 shapes at the shipped
        # instance (P=1000, handbook cost factors): the `box` shape wins at
        # f* = 3.629362 (STRESS-limited), with `rect` runner-up at 4.054801
        # (DEFLECTION-limited). Two constraints only (stress + deflection);
        # the diverse per-shape active sets are the point of the cell. See
        # Test/scratch/cantilever_section_sweeps/ for the full sweep.
        return 3.629362


class PressureVesselHeadType(BaseBenchmark):
    """Canonical Sandgren/Kannan-Kramer pressure vessel with a genuine
    NOMINAL-categorical head TYPE.

    The canonical mixed-discrete pressure-vessel cost-minimisation problem
    (Sandgren 1990 / Kannan & Kramer 1994; Yang 2013 true optimum
    6059.714335) extended with one unordered categorical `head` in
    {hemispherical, ellipsoidal, torispherical} that swaps THREE things by
    ASME BPVC Section VIII Division 1 rules: the head required-thickness
    factor (used in the head-thickness constraint g2), the head enclosed
    volume coefficient (used in the volume constraint g3), and a relative
    head-forming cost factor (multiplying the head term of the objective).
    This is a NOMINAL-by-construction categorical (different ASME thickness/
    volume equations per head type, not a swapped material constant) — the
    fully-mixed (integer + continuous + categorical) member of the
    welded_beam_categorical / spring_material / cantilever_section /
    pressure_vessel_headtype nominal-categorical family.

    Variables (5):
        x0 = Ts_idx (shell-thickness gauge index)  integer  [1, 99] -> Ts = Ts_idx * 0.0625 in
        x1 = Th_idx (head-thickness gauge index)    integer  [1, 99] -> Th = Th_idx * 0.0625 in
        x2 = R      (inner radius)                  continuous [10.0, 200.0] in
        x3 = L      (cylindrical shell length)       continuous [10.0, 200.0] in
        x4 = head   categorical {hemispherical, ellipsoidal, torispherical}
    Ts_idx / Th_idx are STEEL-PLATE GAUGE indices (genuine discreteness — the
    plate is only available in 1/16 in increments), matching the registered
    `pressure_vessel` (Gandomi 2011 / Kannan-Kramer) benchmark's treatment of
    the same two variables. L's bound is [10, 200] (VERIFIED against the
    installed `bocode.Engineering.PressureVessel.__init__` bounds, which are
    `[(0.0625, 6.1875), (0.0625, 6.1875), (10, 200), (10, 200)]`) — an
    earlier spec draft stated L in [10, 240], but 240 only appears as the
    (deliberately redundant/non-binding) g4 constraint threshold in the
    classic Kannan-Kramer/Sandgren formulation, not as L's box bound; using
    240 as the box bound lets L push past the true bound and admits spurious
    feasible points cheaper than the literature optimum (verified and fixed;
    see `Test/scratch/pv_headtype_sweeps/`).

    Objective (minimise fabrication cost; canonical Sandgren/Kannan-Kramer
    cost with a forming-cost factor on the head term):
        cost = 0.6224 Ts R L + forming[head] * 1.7781 Th R**2
             + 3.1661 Ts**2 L + 19.84 Ts**2 R
    At the HEMISPHERICAL head (forming = 1.0), this reduces EXACTLY to the
    classic textbook cost formula, so the canonical anchor point reproduces
    the literature optimum 6059.714335 exactly (see `_canonical_eval`).

    Four inequality constraints g(x) <= 0, NORMALISED to relative violation
    (matching `WeldedBeamCategorical` / `SpringMaterial` / `CantileverSection`'s
    convention):
        g1 (shell thickness): 0.0193 R / Ts - 1.0            (ASME UG-27 shell)
        g2 (head thickness):  head_factor[head] R / Th - 1.0 (ASME UG-32, per head)
        g3 (volume):          1.0 - (pi R**2 L + head_vol2[head] R**3) / 1_296_000.0
                               (enclosed volume >= 750 ft^3 = 1,296,000 in^3)
        g4 (length):          L / 240.0 - 1.0
    g4 is DELIBERATELY REDUNDANT/non-binding given L's own box bound
    [10, 200] (see Variables above) — this mirrors the classic Kannan-Kramer/
    Sandgren formulation, where g4's threshold (240) is looser than the
    variable's own upper bound (200) and never activates. Kept in the
    constraint list for formulation fidelity, not because it ever binds.
    Folded into the same quadratic soft penalty on NORMALISED violation
    (`_PENALTY` = 1e5, `_CAP` = 1e6).

    Per-head ASME factors (`_HEAD_FACTOR`, `_HEAD_VOL2`, `_FORMING`) — ALL
    VERIFIED, not invented:
        head_factor[head] = required (t/R) minimum for the head, used in g2.
            hemispherical  0.00954  : CANONICAL/LITERATURE Kannan-Kramer/
                Sandgren value (ASME hemispherical t = P R / (2 S E - 0.2 P)).
            ellipsoidal    0.01908  : derived by the EXACT ASME UG-32 ratio to
                hemispherical (2:1 ellipsoidal t = P R / (S E - 0.1 P) is
                exactly 2x the hemispherical thickness formula at the same
                P, R, S, E) — a RATIO derivation, not an invented number.
            torispherical  0.03378  : derived by the EXACT ASME UG-32
                torispherical thickness formula t = 0.885 P L_head /
                (S E - 0.1 P) with the standard L_head = 2R (crown radius =
                vessel diameter) substituted, again as a ratio to the
                hemispherical value at the same P, R, S, E.
        head_vol2[head] = TWO-HEAD enclosed volume coefficient x R**3
            (the vessel's two end caps together), used in g3.
            hemispherical  4.18879  = (4/3) pi   : two hemispheres = one full
                sphere of radius R — CANONICAL closed-form solid-geometry result.
            ellipsoidal    2.09440  = (2/3) pi    : standard 2:1 ellipsoidal
                head has depth R/2, giving exactly half the hemispherical
                two-head volume — CANONICAL closed-form result.
            torispherical  1.29440  = 2 x 0.6472  : DECLARED APPROXIMATION for
                a standard ASME L = D, r = 0.06 D torispherical head, whose
                volume is approximately 0.6472 R**3 per head (a documented
                approximation for the standard torispherical proportions, not
                an exact closed form like the hemi/ellipsoidal cases). Swept
                in the verification probe.
        forming[head] = relative head-FORMING cost factor, DECLARED PROXY
            normalised to hemispherical = 1.00 (torispherical is the cheapest
            head type to form; ellipsoidal intermediate): hemispherical 1.00,
            ellipsoidal 0.92, torispherical 0.85. Swept in the verification
            probe.

    `_canonical_eval` reproduces the SAME physics at the HEMISPHERICAL head,
    canonical continuous point Ts=0.8125, Th=0.4375,
    R=42.098445595854923, L=176.636595842779192 -> cost == 6059.714335
    (to 1e-3), with g1 and g3 active/binding (shell thickness and volume) and
    g2, g4 slack (head thickness and length) — reproducing Yang (2013)'s
    6059.714335056. Because Ts/Th are gauge indices in the shipped variable
    encoding, `__call__` is also tested at the nearest gauge point
    Ts_idx=13 (-> Ts=0.8125), Th_idx=7 (-> Th=0.4375).

    `optimal_value()` returns 6059.714335: hemispherical is the GLOBAL
    optimum across all three heads at the shipped instance — it needs the
    LEAST head thickness (smallest `head_factor`) AND encloses the MOST
    two-head volume (largest `head_vol2`), so it dominates ellipsoidal and
    torispherical (whose 2x-3.5x head_factor and volume penalties are not
    recoverable by the 0.85-1.00 forming-cost spread). See
    `Test/scratch/pv_headtype_sweeps/` for the grid+SLSQP per-head
    conditional-optimum sweep confirming this.

    This cell is a PURE CERTIFICATION cell: hemispherical is the global
    optimum at ALL pressures, with NO decision flip. The verification probe
    runs a pressure-scale sweep (lowering `head_factor` the way lowering the
    design pressure P would) and finds hemispherical STILL wins at every
    scale down to hf_scale = 0.005 — no flip to torispherical occurs. The
    reason is structural: the head-VOLUME term (constraint g3) is
    pressure-INDEPENDENT (`head_vol2` is a fixed geometric constant, not a
    function of the thickness/pressure factor), and hemispherical ALWAYS
    encloses the most two-head volume (4.18879 R**3 vs 2.09440 / 1.29440),
    so scaling `head_factor` down relaxes only the thickness constraint g2
    and never overturns hemispherical's volume dominance. This deliberately
    CONTRASTS with `spring_material` and `cantilever_section`, which carry
    the decision-flipping LOAD (a cross-level optimum crossover); this cell
    instead certifies a single robust winner across the whole operating
    range. (An earlier draft of this docstring claimed a low-pressure flip
    to torispherical — that claim was WRONG and has been removed; the probe
    confirms no such flip exists.)

    Anchors: Sandgren (1990); Kannan & Kramer (1994); Yang (2013) (true
    optimum 6059.714335, matching the registered `pressure_vessel` bocode
    benchmark's Ts/Th gauge-index treatment and its own certified `optimal`
    override -- both were independently corrected to 6059.714335 by the
    verified-optima audit, 2026-07-29, catch #1. The Gandomi (2011) value
    5885.33 is the CONTINUOUS-thickness literature optimum for the same
    non-head-typed problem family; it sits off the 0.0625 gauge grid and is
    not reachable once Ts/Th are restricted to the grid within this L<=200
    box, so it is no longer the registered benchmark's anchor).
    """

    # head -> required (t/R) minimum, used in g2. See class docstring for
    # ASME UG-32 provenance (hemi canonical/literature; ellipsoidal and
    # torispherical by exact ASME thickness-formula ratio to hemi).
    _HEAD_FACTOR: dict[str, float] = {
        "hemispherical": 0.00954,
        "ellipsoidal": 0.01908,
        "torispherical": 0.03378,
    }
    # head -> two-head enclosed-volume coefficient x R**3, used in g3.
    # hemi/ellipsoidal exact closed-form; torispherical a declared approx.
    _HEAD_VOL2: dict[str, float] = {
        "hemispherical": 4.18879,
        "ellipsoidal": 2.09440,
        "torispherical": 1.29440,
    }
    # head -> relative forming-cost factor (DECLARED PROXY, hemi = 1.0).
    _FORMING: dict[str, float] = {
        "hemispherical": 1.00,
        "ellipsoidal": 0.92,
        "torispherical": 0.85,
    }
    _HEADS = list(_HEAD_FACTOR.keys())

    _GAUGE = 0.0625      # steel-plate thickness gauge increment (in)
    _VOL_MIN = 1_296_000.0  # 750 ft^3 in in^3

    _PENALTY = 1.0e5     # weight on NORMALISED (relative) constraint violation
    _CAP = 1.0e6         # cap penalised value (match BoCode adapter convention)

    def __init__(self) -> None:
        self.search_space = MixedVariableSearchSpace(
            variables=[
                VariableDef("Ts_idx", "integer", bounds=(1, 99)),
                VariableDef("Th_idx", "integer", bounds=(1, 99)),
                VariableDef("R", "continuous", bounds=(10.0, 200.0)),
                VariableDef("L", "continuous", bounds=(10.0, 200.0)),
                VariableDef("head", "categorical", categories=self._HEADS),
            ]
        )
        self.n_evals = 0

    @staticmethod
    def _physics(Ts: float, Th: float, R: float, L: float,
                 head_factor: float, head_vol2: float, forming: float) -> dict:
        """Shared ASME-adjacent pressure-vessel physics: cost + the
        4-constraint list. Used identically by `__call__` (per-head
        `head_factor`, `head_vol2`, `forming`) and by `_canonical_eval`
        (fixed hemispherical values) — the SAME formulas, only the three
        head-dependent inputs differ.
        """
        eps = 1e-9
        Ts = max(Ts, eps)
        Th = max(Th, eps)
        R = max(R, eps)
        L = max(L, eps)

        cost = (
            0.6224 * Ts * R * L
            + forming * 1.7781 * Th * R ** 2
            + 3.1661 * Ts ** 2 * L
            + 19.84 * Ts ** 2 * R
        )
        g = [
            0.0193 * R / Ts - 1.0,                                          # g1: shell thickness
            head_factor * R / Th - 1.0,                                     # g2: head thickness
            1.0 - (math.pi * R ** 2 * L + head_vol2 * R ** 3) / PressureVesselHeadType._VOL_MIN,  # g3: volume
            L / 240.0 - 1.0,                                                # g4: length
        ]
        return {"cost": cost, "g": g}

    def __call__(self, x: torch.Tensor) -> float:
        Ts_idx = max(1, min(int(round(float(x[0]))), 99))
        Th_idx = max(1, min(int(round(float(x[1]))), 99))
        Ts = Ts_idx * self._GAUGE
        Th = Th_idx * self._GAUGE
        eps = 1e-9
        R = max(float(x[2]), eps)
        L = max(float(x[3]), eps)
        head = self._HEADS[max(0, min(int(round(float(x[4]))), len(self._HEADS) - 1))]

        phys = self._physics(Ts, Th, R, L, self._HEAD_FACTOR[head], self._HEAD_VOL2[head], self._FORMING[head])

        violation = sum(max(gi, 0.0) ** 2 for gi in phys["g"])
        val = phys["cost"] + self._PENALTY * violation
        self.n_evals += 1
        return float(min(val, self._CAP))

    @classmethod
    def _canonical_eval(cls, Ts: float, Th: float, R: float, L: float, head: str = "hemispherical") -> dict:
        """Test hook: evaluate the SAME physics (`_physics`) at a given
        (Ts, Th, R, L, head). Reproduces the textbook canonical anchor at
        Ts=0.8125, Th=0.4375, R=42.098445595854923, L=176.636595842779192,
        head="hemispherical" -> cost == 6059.714335 (Yang 2013).
        """
        return cls._physics(
            Ts, Th, R, L,
            cls._HEAD_FACTOR[head], cls._HEAD_VOL2[head], cls._FORMING[head],
        )

    def optimal_value(self) -> float:
        # Hemispherical is the GLOBAL optimum across all 3 heads at the
        # shipped (canonical-pressure) instance; see class docstring and
        # Test/scratch/pv_headtype_sweeps/ for the grid+SLSQP confirmation.
        return 6059.714335
