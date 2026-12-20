"""Constrained bbob-mixint control cells — JCISE referee response, M1.3.

The referee's M1 confound: every engineering cell in the suite is
penalty-constrained and every bbob-mixint cell is box-only, so "tier"
(engineering vs. synthetic) is perfectly confounded with "constrainedness".
Within-tier splits (M1.1) and the CEI-lite constraint-handling swap (M1.2,
`turbo_tabpfn_cei` / `gp_cei`) both leave that confound intact — CEI changes
*how* the 3 constrained engineering cells are optimized, it does not add a
constraint to any bbob-mixint cell. This module builds the genuinely clean
control: the SAME penalty protocol used by every engineering cell, folded
onto a bbob-mixint cell, so the FM-GP margin can be read constrained-vs-
unconstrained *within* the synthetic tier and compared against the
engineering tier's own constrained/unconstrained split.

Penalty protocol (verbatim match, not a re-derivation):
    val = f(x) + w * sum_j max(g_j(x), 0)^2,  w = 1e6,
    clamped to [-w, w] if |val| > w or non-finite.
This is `mvbo.benchmarks.bocode_adapter._BocodeAdapter.__call__` (default
``penalty_weight=1e6``, see lines ~134-137 and ~164-165 of that module) and
is duplicated verbatim (not imported, to keep this module self-contained,
mirroring `speed_reducer_canonical.SpeedReducerCanonical.__call__`, which
does the same for the same reason). It is also the exact formula stated in
`Paper/sections/04_experiments.tex` ("Constraint handling": *"returning
f(x) + w sum_j max(g_j(x),0)^2 with w = 10^6 ... clamped to +-w"*).

Constrained cells built here (twins of the existing UNCONSTRAINED headline
cells `bbob_f1_10d`, `bbob_f3_10d`, `bbob_f15_10d` in
`cache/final_suite_v3/trajectories.parquet`, 10 seeds, 20+200 budget, core
arms already on disk — the paired unconstrained baseline for the M1.3
margin comparison):
    bbob_f1_10d_constrained
    bbob_f3_10d_constrained
    bbob_f15_10d_constrained

Synthetic constraint: g(x) = sum_i((x_i - c_i) / (hi_i - lo_i))^2 - r^2 <= 0,
an axis-aligned ball centred on the box midpoint in box-NORMALISED
coordinates (so it is well-defined across the mixed integer/continuous
per-dim bound ranges bbob-mixint uses). r^2 is Monte-Carlo calibrated (see
`_RADIUS2_10D`) so the feasible region is a genuine, non-degenerate ~33% of
the box volume at dim=10 — neither trivially always-feasible (no
constraint-handling burden) nor near-empty (a needle-in-a-haystack search
problem unrelated to what the engineering cells present).
"""

from __future__ import annotations

import math

import torch

from mvbo.benchmarks.benchmark_definitions import BaseBenchmark
from mvbo.benchmarks.bocode_adapter import _bbob_mixint_integer_dims, _normalise_bounds
from mvbo.utils.search_space import MixedVariableSearchSpace, VariableDef

# Identical quadratic-penalty weight + clamp used by every engineering cell
# (bocode_adapter._BocodeAdapter default penalty_weight=1e6) and by the
# native speed_reducer_canonical.SpeedReducerCanonical (same constant, see
# that module's docstring). Also the value stated in the paper's
# "Constraint handling" paragraph (04_experiments.tex).
_PENALTY_WEIGHT = 1e6

# Squared radius of the box-normalised L2-ball feasibility constraint.
# Monte-Carlo calibrated (300k uniform samples over [0,1]^10, seed 0):
# r=0.85 -> feasible_frac ~= 0.331 at dim=10. Full r-vs-fraction table:
# r=0.80 -> 0.212, r=0.85 -> 0.331, r=0.90 -> 0.475.
_RADIUS2_10D = 0.7225  # r = 0.85


class BBOBMixintConstrained(BaseBenchmark):
    """A bbob-mixint (COCO, via bocode) cell with a synthetic ellipsoidal
    constraint folded through the identical engineering penalty protocol.

    Args:
        fn_id: COCO bbob function number (1=Sphere, 3=Rastrigin,
            15=Rastrigin-Bueche under the bbob-mixint reindexing bocode
            uses — matches `benchmark_registry._make_bbob_factory`).
        dim: Problem dimensionality (10, to match the existing
            `bbob_f{1,3,15}_10d` unconstrained twins).
        instance: COCO instance number (1, matching the existing cells).
        radius2: Squared radius of the feasibility ball in box-normalised
            coordinates. Defaults to the dim=10 Monte-Carlo calibration.
    """

    def __init__(
        self,
        fn_id: int,
        dim: int,
        instance: int = 1,
        radius2: float | None = None,
    ) -> None:
        import bocode  # noqa: PLC0415 — defer; bocode is an optional dep

        self._problem = bocode.BBOB.BBOB_MixInt(
            dim=dim, function_number=fn_id, instance_number=instance,
        )
        self._fn_id = fn_id
        self._dim = dim

        bounds = _normalise_bounds(self._problem.bounds)
        if len(bounds) != dim:
            raise ValueError(
                f"bbob-mixint reports dim={dim} but bounds has len={len(bounds)}"
            )
        int_set = _bbob_mixint_integer_dims(dim)
        variables = [
            VariableDef(
                name=f"x{i}",
                var_type="integer" if i in int_set else "continuous",
                bounds=(lo, hi),
            )
            for i, (lo, hi) in enumerate(bounds)
        ]
        self.search_space = MixedVariableSearchSpace(variables=variables)
        self._bounds = bounds
        self._radius2 = float(radius2) if radius2 is not None else _RADIUS2_10D

    def __call__(self, x: torch.Tensor) -> float:
        xv = x.detach().to(torch.float64).reshape(-1).clone()
        X32 = xv.reshape(1, -1).to(torch.float32)
        out = self._problem.evaluate(X32)
        values = out[0] if isinstance(out, tuple) else out
        raw_objective = float(values.reshape(-1)[0].item())

        # Synthetic ellipsoidal constraint g(x) <= 0 in box-normalised coords.
        u_sq_dev = 0.0
        for i, (lo, hi) in enumerate(self._bounds):
            u = (float(xv[i]) - lo) / (hi - lo)
            u_sq_dev += (u - 0.5) ** 2
        g = u_sq_dev - self._radius2
        violation = max(g, 0.0) ** 2
        val = raw_objective + _PENALTY_WEIGHT * violation
        feasible = g <= 0.0

        # Same last_eval_info contract as _BocodeAdapter / SpeedReducerCanonical
        # so feasible-fraction / time-to-first-feasible logging works unchanged.
        self.last_eval_info = {
            "raw_objective": raw_objective,
            "constraints": [float(g)],
            "violation": float(violation),
            "feasible": bool(feasible),
        }

        if not math.isfinite(val) or abs(val) > _PENALTY_WEIGHT:
            val = math.copysign(_PENALTY_WEIGHT, val) if math.isfinite(val) else _PENALTY_WEIGHT
        return val

    def optimal_value(self) -> float | None:
        # Unknown under the synthetic constraint: the unconstrained bbob
        # optimum need not lie inside the feasibility ball, and no
        # constrained solve has been run to find the true constrained
        # optimum. Same documented convention as SVMBenchmark / the HPO
        # benchmarks (benchmark_definitions.py, hpo_benchmarks.py): the
        # M1.3 analysis reads the paired margin against the unconstrained
        # twin (bbob_f{1,3,15}_10d), not an absolute-regret readout.
        return None


__all__ = ["BBOBMixintConstrained"]
