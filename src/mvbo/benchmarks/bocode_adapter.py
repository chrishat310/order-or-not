"""Adapter wrapping :mod:`bocode` problems into the mvbo BaseBenchmark API.

bocode (https://github.com/rosenyu304/BOCoDe) bundles the engineering-design
problem zoo (formerly OptBenchmarkLibrary) and the BBOB-mixint suite (formerly
requiring a manual cocoex build) into a single ``pip install bocode``. This
module provides one thin adapter that exposes any bocode problem through the
``BaseBenchmark`` contract used by the BO loop and the registry.

Sign / constraint conventions across bocode are NOT uniform:

- ``bocode.Engineering.<...>`` problems internally negate cost so the raw
  return is a maximisation target. We pass ``negate=True`` to recover cost.
- ``bocode.BoTorch.<...>`` problems return raw objective values from the
  underlying botorch test function (minimisation; multi-objective for some
  classes — we take the first objective).
- ``bocode.BBOB.BBOB_MixInt`` calls cocoex directly and returns f(x) for
  minimisation. ``negate=False``.

All bocode problems return ``(values, constraints)`` from ``evaluate(X)``;
``constraints`` is None when ``num_constraints == 0``. The convention for
inequality constraints is ``g(x) <= 0`` feasible (verified against
ReinforcedConcreteBeam and the WeldedBeam BoTorch source). Violations are
folded into a quadratic soft penalty.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch

from mvbo.benchmarks.benchmark_definitions import BaseBenchmark
from mvbo.utils.search_space import MixedVariableSearchSpace, VariableDef


def _normalise_bounds(bounds) -> list[tuple[float, float]]:
    """Convert bocode bounds to a list of ``(low, high)`` tuples.

    Handles three bocode formats:
    - Tensor of shape (dim, 2): standard (lo, hi) per row.
    - Set/frozenset per dim (e.g. GearTrain discrete values): take min/max.
    - Tuple/list per dim: some problems store (hi, lo) — we sort to (lo, hi).
    """
    if torch.is_tensor(bounds):
        return [
            (float(bounds[i, 0]), float(bounds[i, 1]))
            for i in range(bounds.shape[0])
        ]
    result = []
    for b in bounds:
        if isinstance(b, (set, frozenset)):
            vals = sorted(float(v) for v in b)
            result.append((vals[0], vals[-1]))
        else:
            a, c = float(b[0]), float(b[1])
            result.append((min(a, c), max(a, c)))
    return result


class _BocodeAdapter(BaseBenchmark):
    """Wrap a bocode ``BenchmarkProblem`` as a single-objective minimisation task."""

    def __init__(
        self,
        problem,
        *,
        integer_dims: Iterable[int] | None = None,
        discrete_values: dict[int, Iterable[float]] | None = None,
        negate: bool = False,
        optimal: float | None = None,
        penalty_weight: float = 1e6,
    ) -> None:
        self._problem = problem
        self._negate = bool(negate)
        self._optimal_override = (
            None if optimal is None else float(optimal)
        )
        self._penalty_weight = float(penalty_weight)

        bounds = _normalise_bounds(problem.bounds)
        if len(bounds) != problem.dim:
            raise ValueError(
                f"bocode problem reports dim={problem.dim} but bounds has "
                f"len={len(bounds)}"
            )
        int_set = set(int(i) for i in integer_dims) if integer_dims else set()
        # Discrete value-set dims: reparameterize as an INTEGER INDEX in [0, K-1]
        # (bbob-mixint style); __call__ maps the index back to the real value before
        # evaluation. Reuses the existing integer rounding (round-inside-the-model,
        # per Garrido-Merchan & Hernandez-Lobato 2020). Handles arbitrary ordered
        # sets (e.g. euler's 12 values) and uniform grids (e.g. pressure_vessel 0.0625).
        self._discrete_values: dict[int, torch.Tensor] = {}
        if discrete_values:
            for d, vals in discrete_values.items():
                self._discrete_values[int(d)] = torch.tensor(
                    sorted(float(v) for v in vals), dtype=torch.float64
                )
        variables = []
        for i, (lo, hi) in enumerate(bounds):
            if i in self._discrete_values:
                k = int(self._discrete_values[i].numel())
                variables.append(
                    VariableDef(name=f"x{i}", var_type="integer", bounds=(0.0, float(k - 1)))
                )
            else:
                variables.append(
                    VariableDef(
                        name=f"x{i}",
                        var_type="integer" if i in int_set else "continuous",
                        bounds=(lo, hi),
                    )
                )
        self.search_space = MixedVariableSearchSpace(variables=variables)
        # Calibrate the constraint penalty from a one-time domain probe (sets
        # per-constraint scales + objective-scaled penalty weight; see below).
        self._calibrate_penalty()

    # ------------------------------------------------------------------
    # Evaluation + constraint penalty
    # ------------------------------------------------------------------

    def _eval_raw(self, x: torch.Tensor) -> tuple[float, torch.Tensor | None]:
        """Map ``x`` to eval space, evaluate, return ``(objective, constraints|None)``.

        ``objective`` already has ``negate`` applied (minimisation sense). Constraints
        are the raw ``g`` (``<= 0`` feasible); ``None`` when the problem is unconstrained.
        """
        X = x.detach().to(torch.float64).reshape(1, -1).clone()
        for d, vals in self._discrete_values.items():
            idx = int(torch.clamp(torch.round(X[0, d]), 0, vals.numel() - 1).item())
            X[0, d] = float(vals[idx])
        X = X.to(torch.float32)
        out = self._problem.evaluate(X)
        if isinstance(out, tuple):
            values = out[0]
            if len(out) >= 3:
                # CEC2020-RW 3-tuple (values, equality, inequality); both constraint
                # blocks are `<= 0` feasible (equalities pre-formatted as |h|-tol).
                # The old 2-tuple path read only out[1] (equality, usually empty) and
                # silently dropped out[2]; concatenating both fixes that.
                constraints = torch.cat(
                    [out[1].detach().reshape(-1), out[2].detach().reshape(-1)]
                )
            elif len(out) > 1 and out[1] is not None:
                constraints = out[1].detach().reshape(-1)
            else:
                constraints = None
        else:
            values, constraints = out, None
        val = float(values.reshape(-1)[0].item())
        if self._negate:
            val = -val
        if constraints is not None:
            constraints = constraints.detach().reshape(-1).to(torch.float64)
            if constraints.numel() == 0:
                constraints = None
        return val, constraints

    def _calibrate_penalty(self, n_probe: int = 256, probe_seed: int = 12345) -> None:
        """Probe the domain once to scale the constraint penalty.

        The old penalty summed RAW ``clamp(g, 0)**2`` (constraints in physical units —
        cantilever stress ~1e7, deflection ~1, ratio ~10) times a flat 1e6, then
        clamped the result to 1e6. Result: one large-magnitude constraint dominated all
        others, the value saturated the clamp, and *every* infeasible point returned the
        same 1e6 -> a flat penalty landscape with no gradient toward feasibility (the
        cantilever_beam degeneracy). Here we instead:
          * normalise each constraint by a fixed per-constraint scale s_i = p90(|g_i|)
            over a pinned Sobol probe, so all constraints are O(1) and commensurable;
          * use a LINEAR sum of positive parts (no squaring);
          * scale the penalty by the objective's own magnitude M = p90(|f|) so an
            infeasible point is dominated but still ORDERED by its violation;
          * drop the flat clamp (only a high inf-sentinel for NaN/singular geometry).
        Scales are fixed (pinned probe seed) -> the benchmark stays reproducible and
        seed-independent. Feasible points are UNCHANGED (penalty 0 -> val = objective).
        """
        self._constraint_scales: torch.Tensor | None = None
        self._penalty_M: float = 1.0
        self._inf_sentinel: float = self._penalty_weight  # unconstrained default
        try:
            X_probe = self.search_space.sample_sobol(n_probe, seed=probe_seed)
        except Exception:  # noqa: BLE001 — never let calibration break construction
            return
        vals: list[float] = []
        grows: list[torch.Tensor] = []
        for i in range(X_probe.shape[0]):
            try:
                v, g = self._eval_raw(X_probe[i])
            except Exception:  # noqa: BLE001 — singular geometry etc.
                continue
            if math.isfinite(v):
                vals.append(v)
            if g is not None:
                grows.append(g)
        if not grows:
            return  # unconstrained -> penalty path stays inert
        ncon = max(int(g.numel()) for g in grows)
        G = torch.stack([g for g in grows if g.numel() == ncon]).abs()
        finite_rows = torch.isfinite(G).all(dim=1)
        G = G[finite_rows]
        if G.shape[0] >= 2:
            scales = torch.quantile(G, 0.9, dim=0)
        else:
            scales = torch.ones(ncon, dtype=torch.float64)
        self._constraint_scales = torch.clamp(scales, min=1e-9)
        v = torch.tensor([x for x in vals if math.isfinite(x)], dtype=torch.float64)
        if v.numel() >= 2:
            M = max(float(torch.quantile(v.abs(), 0.9)), float(v.max() - v.min()), 1.0)
        else:
            M = 1.0
        self._penalty_M = M
        self._inf_sentinel = M * 100.0 + 100.0  # well above the near-feasible range

    def __call__(self, x: torch.Tensor) -> float:
        val, g = self._eval_raw(x)
        if g is not None and self._constraint_scales is not None and g.numel() == self._constraint_scales.numel():
            g_norm = g / self._constraint_scales
            violation = float(torch.clamp(g_norm, min=0.0).sum())
            val = val + self._penalty_M * violation
        # Only catch NaN/inf (singular geometry) and bound extreme deep-infeasible
        # values; the informative near-feasible range sits far below the sentinel,
        # so the penalty gradient toward feasibility is preserved (unlike the old
        # flat clamp that collapsed every infeasible point to the same value).
        if not math.isfinite(val):
            val = self._inf_sentinel
        elif abs(val) > self._inf_sentinel:
            val = math.copysign(self._inf_sentinel, val)
        return val

    def optimal_value(self) -> float | None:
        """Return the known/certified optimum in THIS adapter's minimisation convention.

        Contract: if an ``optimal`` override was supplied at construction, it is
        returned VERBATIM -- it must already be in the adapter's minimisation
        convention (i.e. post-negate, the same convention as ``__call__``'s
        return value). No sign flip is applied to the override here. Only
        ``problem.optimum`` (bocode's own, internal convention, which may be
        negated relative to ours for the Engineering suite) gets the
        ``self._negate`` flip below. Passing an override that is still in
        bocode's internal convention silently produces a wrong-sign/wrong-scale
        anchor (see the EulerBernoulliBeamBending fix in benchmark_registry.py,
        verified-optima audit 2026-07-29 catch #3) -- always convert by hand
        before calling ``make_bocode_engineering``/``make_bocode_botorch``.
        """
        if self._optimal_override is not None:
            return self._optimal_override
        opt = getattr(self._problem, "optimum", None)
        if opt is None:
            return None
        if torch.is_tensor(opt):
            try:
                v = float(opt.item())
            except (RuntimeError, ValueError):
                return None
        else:
            try:
                v = float(opt)
            except (TypeError, ValueError):
                return None
        if v != v or v in (float("inf"), float("-inf")):
            return None
        return -v if self._negate else v


def make_bocode_engineering(
    class_name: str,
    *,
    integer_dims: Iterable[int] | None = None,
    discrete_values: dict[int, Iterable[float]] | None = None,
    optimal: float | None = None,
    penalty_weight: float = 1e6,
) -> _BocodeAdapter:
    """Wrap ``bocode.Engineering.<class_name>()`` (cost is internally negated).

    ``optimal``, if given, must be supplied in MINIMISATION convention
    (post-negate, i.e. the raw positive cost) -- it is returned verbatim by
    ``_BocodeAdapter.optimal_value()``, not passed through the negate flip.
    """
    import bocode  # noqa: PLC0415 — defer; bocode is an optional dep
    cls = getattr(bocode.Engineering, class_name)
    return _BocodeAdapter(
        cls(),
        integer_dims=integer_dims,
        discrete_values=discrete_values,
        negate=True,
        optimal=optimal,
        penalty_weight=penalty_weight,
    )


def make_bocode_botorch(
    class_name: str,
    *,
    integer_dims: Iterable[int] | None = None,
    discrete_values: dict[int, Iterable[float]] | None = None,
    optimal: float | None = None,
    penalty_weight: float = 1e6,
) -> _BocodeAdapter:
    """Wrap ``bocode.BoTorch.<class_name>()``; uses the first objective only.

    ``integer_dims`` / ``discrete_values`` optionally reparameterise selected
    continuous dimensions as ordered integer-index dims (same mechanism as the
    engineering benchmarks) — e.g. to expose a continuous test problem in a
    nominally mixed-integer form on a fine grid.

    ``optimal``, if given, must be supplied in MINIMISATION convention
    (post-negate) -- it is returned verbatim by
    ``_BocodeAdapter.optimal_value()``, not passed through the negate flip
    (this factory sets ``negate=False``, so botorch's native sign already
    matches, but the contract is the same as ``make_bocode_engineering``).
    """
    import bocode  # noqa: PLC0415
    cls = getattr(bocode.BoTorch, class_name)
    return _BocodeAdapter(
        cls(),
        integer_dims=integer_dims,
        discrete_values=discrete_values,
        negate=False,
        optimal=optimal,
        penalty_weight=penalty_weight,
    )


def make_bocode_cec(
    class_name: str,
    *,
    integer_dims: Iterable[int] | None = None,
    discrete_values: dict[int, Iterable[float]] | None = None,
    negate: bool = True,
    optimal: float | None = None,
    penalty_weight: float = 1e6,
) -> _BocodeAdapter:
    """Wrap a ``bocode.CEC.CEC2020_RW_Constrained.<class_name>`` problem.

    These are Suganthan's official CEC2020 real-world constrained suite. Two quirks
    vs the Engineering problems:

    1. ``evaluate`` returns a 3-tuple ``(values, equality, inequality)`` — handled in
       ``_BocodeAdapter.__call__`` (both blocks are ``<= 0`` feasible).
    2. ``num_constraints`` is mislabeled (often 0) while the constraints ARE computed
       and returned; we read them from the tensors, not the attribute.

    The optimisation DIRECTION is per-problem and the stored ``optimum`` is in the
    ORIGINAL sense: a *minimisation* problem (e.g. clutch-brake mass) uses
    ``negate=True`` with ``optimal=+f*``; a *maximisation* problem (e.g. bearing load
    capacity, source returns ``-Cd``) uses ``negate=False`` with ``optimal=-f*``.
    Always validate the sign against the stored optimum at wire time.
    """
    import bocode  # noqa: PLC0415
    cls = getattr(bocode.CEC, class_name)
    return _BocodeAdapter(
        cls(),
        integer_dims=integer_dims,
        discrete_values=discrete_values,
        negate=negate,
        optimal=optimal,
        penalty_weight=penalty_weight,
    )


def _bbob_mixint_integer_dims(dim: int) -> set[int]:
    """bbob-mixint convention: the first ``4*n/5`` dims are integer."""
    return set(range((dim * 4) // 5))


def make_bocode_bbob(
    fn_id: int,
    dim: int,
    instance: int = 1,
) -> _BocodeAdapter:
    """Wrap ``bocode.BBOB.BBOB_MixInt(dim, function_number, instance_number)``."""
    import bocode  # noqa: PLC0415
    problem = bocode.BBOB.BBOB_MixInt(
        dim=dim, function_number=fn_id, instance_number=instance,
    )
    return _BocodeAdapter(
        problem,
        integer_dims=_bbob_mixint_integer_dims(dim),
        negate=False,
    )


__all__ = [
    "make_bocode_engineering",
    "make_bocode_botorch",
    "make_bocode_bbob",
    "make_bocode_cec",
]
