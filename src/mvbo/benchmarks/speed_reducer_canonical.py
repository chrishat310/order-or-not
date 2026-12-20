"""Canonical (11-constraint) Golinski speed-reducer benchmark — native.

The registry's `speed_reducer` (see `benchmark_registry._make_speed_reducer_benchmark`)
wraps bocode's `Engineering.SpeedReducer`, which implements a NON-canonical
variant: 9 constraints (drops the two shaft-stress constraints g10, g11) and
`1.69e6` in g5 (should be `16.9e6`, 10x too small). That variant's true feasible
optimum is ~2885 (SLSQP-verified), well below the registry's stated
2994.471066.
This module is a NATIVE, from-scratch implementation of the
canonical 11-constraint Golinski gearbox — independent of bocode — so it can be
compared directly against the literature optimum.

Canonical source for the 11-constraint / 16.9e6 formulation: Lin, Tsai, Hu &
Chang (2013), "A hybrid EP-SQP algorithm for global optimization problems",
Math. Problems in Engineering 2013:419043, doi:10.1155/2013/419043 (Eq. 1, p.3);
corroborated by MIT OCW ESD.77. bocode is faithful to its own cited source
(Yang & Gandomi 2012, Eng. Computations 29(5), arXiv:1211.6663 Sec 4.4), which
independently prints the 9-constraint/1.69e6 defect — bocode is not "wrong on
its own terms", it just isn't canonical Golinski.

Objective (weight, minimised) and g1-g9 are copied EXACTLY from the verified
primary source `Test/GITBO/TestProblems_Utils/SpeedReducer.py` (that source
negates the whole expression for maximisation; here we minimise the positive
weight directly), with g5 corrected to use `16.9e6` (that source, like bocode,
has `1.69e6`). g10, g11 (shaft-stress constraints on L1/d1 and L2/d2) are ADDED
to restore the canonical 11-constraint formulation — they are not present in
either GITBO's or bocode's implementation.

Variable roles: b=x0, m=x1, z=x2 (integer, number of teeth), L1=x3, L2=x4,
d1=x5, d2=x6.

SLSQP verification (scratch check, this session; 2000 restarts + a tight
local polish, scipy.optimize.minimize method="SLSQP"): with x4 (L2) bounded to
[7.3, 8.3], the canonical 11-constraint problem's optimum is
2994.4710790990544 at x* = (b=3.5, m=0.7, z=17, L1=7.3, L2=7.7154,
d1=3.3502, d2=5.2867) — matching the literature figure 2994.471066 to 5
significant figures, and z sits at its box lower bound (17) while L2* is
STRICTLY INTERIOR to (7.3, 8.3), not at either boundary. The alternative bound
L2 in [7.8, 8.3] (sometimes quoted as "the" canonical bound) does NOT
reproduce this value: it forces L2 to its 7.8 lower bound and the optimum
degrades to ~2996.35 (verified same script/session). So L2 in [7.3, 8.3] is
the bound set actually used here; see the Milestone-1 deliverable report for
the raw SLSQP transcript.
"""

from __future__ import annotations

import math

import torch

from mvbo.benchmarks.benchmark_definitions import BaseBenchmark
from mvbo.utils.search_space import MixedVariableSearchSpace, VariableDef

# SLSQP-verified optimum (this session) — matches the literature figure
# 2994.471066 to 5 significant figures. See module docstring for the
# verification transcript / bound-set decision.
_OPTIMAL_VALUE = 2994.4711

# Same quadratic-penalty weight `_BocodeAdapter` (mvbo.benchmarks.bocode_adapter)
# uses by default, so this native arm is directly comparable to the
# bocode-backed penalty arms on the same weight/clamp convention.
_PENALTY_WEIGHT = 1e6


class SpeedReducerCanonical(BaseBenchmark):
    """Canonical 11-constraint Golinski speed reducer (native, not bocode).

    7 variables, minimising gearbox weight, subject to 11 inequality
    constraints g_j(x) <= 0. Folds constraint violation into the SAME
    quadratic soft penalty (weight 1e6) and magnitude clamp that
    `_BocodeAdapter.__call__` uses, and stashes `last_eval_info` with the
    identical dict contract (`raw_objective`, `constraints`, `violation`,
    `feasible`), so this benchmark is directly paired with the bocode-backed
    penalty arms (e.g. the existing `speed_reducer`).
    """

    def __init__(self) -> None:
        self.search_space = MixedVariableSearchSpace(
            variables=[
                VariableDef("b", "continuous", bounds=(2.6, 3.6)),
                VariableDef("m", "continuous", bounds=(0.7, 0.8)),
                VariableDef("z", "integer", bounds=(17, 28)),
                VariableDef("L1", "continuous", bounds=(7.3, 8.3)),
                # NOTE: 7.3, not 7.8 -- see module docstring's SLSQP verification.
                VariableDef("L2", "continuous", bounds=(7.3, 8.3)),
                VariableDef("d1", "continuous", bounds=(2.9, 3.9)),
                VariableDef("d2", "continuous", bounds=(5.0, 5.5)),
            ]
        )

    def __call__(self, x: torch.Tensor) -> float:
        xv = x.detach().to(torch.float64).reshape(-1).clone()
        xv[2] = torch.round(xv[2])  # round z (pinion tooth count) to nearest int before eval
        b, m, z, L1, L2, d1, d2 = (float(v) for v in xv.tolist())

        # Objective -- copied exactly from Test/GITBO/TestProblems_Utils/SpeedReducer.py
        # (that source negates the whole expression for maximisation; here we
        # minimise the positive weight directly).
        C1 = 0.7854 * b * m * m
        C2 = 3.3333 * z * z + 14.9334 * z - 43.0934
        C3 = 1.508 * b * (d1 * d1 + d2 * d2)
        C4 = 7.4777 * (d1**3 + d2**3)
        C5 = 0.7854 * (L1 * d1 * d1 + L2 * d2 * d2)
        raw_objective = C1 * C2 - C3 + C4 + C5

        # g1-g9 copied exactly from the same source, EXCEPT g5 uses 16.9e6
        # (source has 1.69e6, 10x too small). g10, g11 added (canonical).
        g = torch.tensor(
            [
                27 / (b * m * m * z) - 1,
                397.5 / (b * m * m * z * z) - 1,
                1.93 * L1**3 / (m * z * d1**4) - 1,
                1.93 * L2**3 / (m * z * d2**4) - 1,
                ((745 * L1 / (m * z)) ** 2 + 16.9e6) ** 0.5 / (110 * d1**3) - 1,
                ((745 * L2 / (m * z)) ** 2 + 157.5e6) ** 0.5 / (85 * d2**3) - 1,
                m * z / 40 - 1,
                5 * m / b - 1,
                b / (12 * m) - 1,
                (1.5 * d1 + 1.9) / L1 - 1,
                (1.1 * d2 + 1.9) / L2 - 1,
            ],
            dtype=torch.float32,
        )

        # Fold constraints into the SAME quadratic soft penalty + magnitude
        # clamp as `_BocodeAdapter.__call__` (mvbo.benchmarks.bocode_adapter),
        # duplicated here (rather than imported) to keep this module
        # self-contained; keep in sync if that logic changes.
        violation = torch.clamp(g, min=0.0).pow(2).sum().item()
        val = raw_objective + _PENALTY_WEIGHT * violation
        g_list = [float(v) for v in g.tolist()]
        feasible = bool((g <= 0).all().item())

        self.last_eval_info = {
            "raw_objective": float(raw_objective),
            "constraints": g_list,
            "violation": float(violation),
            "feasible": feasible,
        }

        if not math.isfinite(val) or abs(val) > _PENALTY_WEIGHT:
            val = math.copysign(_PENALTY_WEIGHT, val) if math.isfinite(val) else _PENALTY_WEIGHT
        return val

    def optimal_value(self) -> float:
        return _OPTIMAL_VALUE


__all__ = ["SpeedReducerCanonical"]
