"""MVRSM baseline — the only integer-native surrogate lineage in this suite.

Reference: Laurens Bliek, Arthur Guijt, Sicco Verwer, Mathijs de Weerdt,
"Black-Box Mixed-Variable Optimisation using a Surrogate Model that Satisfies
Integer Constraints", GECCO 2020 Companion. arXiv:2006.04508.
Original code: https://github.com/lbliek/MVRSM (MIT License).

The ``SurrogateModel`` class below (basis-function construction, recursive
least-squares ``update``, ``phi``/``phi_deriv``, ``g``/``g_jac``, and
``minimum``) plus the ``relu``/``relu_deriv``/``scale``/``inv_scale`` helpers
are VENDORED near-verbatim from ``MVRSM.py`` in the repository above
(fetched 2026-08-24 from
``https://raw.githubusercontent.com/lbliek/MVRSM/master/MVRSM.py``), which
carries the following notice in its header::

    # MVRSM uses a piece-wise linear surrogate model for optimization of
    # expensive cost functions with mixed-integer variables.
    # Laurens Bliek, 06-03-2019
    # Source: https://github.com/lbliek/MVRSM
    # Article: Black-box Mixed-Variable Optimization using a Surrogate Model
    #          that Satisfies Integer Constraints, by Laurens Bliek,
    #          Arthur Guijt, Sicco Verwer, Mathijs de Weerdt

The repository is MIT-licensed (per the plan doc and the paper's own
"MIT-licensed" characterization); this file reproduces the surrogate-model
math verbatim and rewrites only the driver loop (``MVRSM_minimize`` in the
original) as ``MVRSMBaseline.run()`` so it fits this codebase's ``Method``
contract: shared Sobol init (instead of MVRSM's own random-eval phase),
``mvbo.utils.logging`` calls, and a ``BOResult`` return.

MIT License (from the upstream ``lbliek/MVRSM`` repository)::

    Permission is hereby granted, free of charge, to any person obtaining a
    copy of this software and associated documentation files (the
    "Software"), to deal in the Software without restriction, including
    without limitation the rights to use, copy, modify, merge, publish,
    distribute, sublicense, and/or sell copies of the Software, and to
    permit persons to whom the Software is furnished to do so, subject to
    the following conditions: the above copyright notice and this
    permission notice shall be included in all copies or substantial
    portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT
    WARRANTY OF ANY KIND.

Adaptation notes (deviations from the vendored driver loop):

  - **Search-space permutation.** The upstream code assumes the first
    ``num_int`` columns of ``x`` are the integer variables and the rest are
    continuous. This codebase's :class:`~mvbo.utils.search_space.
    MixedVariableSearchSpace` interleaves variable types in problem-defined
    order, so ``run()`` builds a permutation ``perm = discrete_dims +
    continuous_dims`` (discrete = integer ∪ categorical dims, ascending
    original index), does all surrogate-model work in that permuted space,
    and scatters back via ``x_orig[perm] = x_permuted`` before calling
    ``objective_fn``.
  - **Categorical dims.** This codebase encodes categorical variables as
    integer indices in ``[0, n_categories - 1]`` (see ``search_space.py``),
    the same ordinal encoding every other baseline here uses for its
    "discrete" dims (e.g. ``pr_baseline.py``'s ``cat_dims``). MVRSM's
    integer-dim basis construction (tent functions with breakpoints at
    every level) is applied to categorical dims under that same encoding —
    a genuine one-hot MVRSM was not in the upstream reference and is out of
    scope here.
  - **Init phase.** Upstream MVRSM interleaves ``rand_evals`` fully-random
    evaluations into its main loop. This codebase's paired-seeds discipline
    requires every method to warm-start from the SAME shared Sobol design
    (``_shared_init.shared_init_X``), so ``rand_evals`` is effectively 0:
    all ``n_init`` shared points are evaluated up front and fed through
    ``model.update`` before the first ``model.minimum`` call, and every one
    of the ``n_iterations`` main-loop steps applies the reference's
    surrogate-minimize + explore machinery (skipping only the *last*
    iteration's exploration step, matching upstream's "end at the exact
    surrogate minimum" behaviour — upstream skips the last *two* out of its
    combined init+main budget; only one exploitation-only budget maps in
    a scheme where init is entirely separate).
  - **Scaling reference ``y0``.** Set from the first shared-init evaluation
    (index 0), matching upstream's "first evaluated objective value" choice.
  - **Determinism.** ``np.random.seed`` / ``random.seed`` / ``torch.
    manual_seed`` are all set from ``self.seed`` at the top of ``run()``
    (upstream relies on global ``numpy``/``random`` state with no seeding),
    matching this repo's other baselines (e.g. ``pr_baseline.py``).
"""

from __future__ import annotations

import math
import random as _random
import time

import numpy as np
import torch
from scipy.optimize import Bounds, minimize
from torch import Tensor

from mvbo.bo_loop import BOResult
from mvbo.utils.logging import log_final, log_init, log_iteration

from .base import BaseBaseline
from ._shared_init import shared_init_X


def _x_proposed_extra(x) -> dict:
    """Flatten a proposal into per-dim ``x_proposed/dim*`` scalars for W&B.

    WITHOUT THIS THE ARM IS FEASIBILITY-UNCORRECTABLE, AND SILENTLY SO.
    ``recompute_feasible_ybest.py`` decodes each proposal from these columns to
    re-evaluate the RAW objective at points it can verify feasible. An arm that
    omits them is recorded as ``missing_cols`` in xpull_errors.csv, its runs
    are never evaluated, and the patch step writes NaN -- which downstream
    reads as "never found a feasible design". Mirrors pr_baseline.py /
    smac_baseline.py.
    """
    v = x.detach().flatten().tolist() if isinstance(x, torch.Tensor) else list(x)
    return {f"x_proposed/dim{j}": float(u) for j, u in enumerate(v)}

# ---------------------------------------------------------------------------
# Vendored from lbliek/MVRSM (MIT). See module docstring for provenance.
# ---------------------------------------------------------------------------


def _relu(x: np.ndarray) -> np.ndarray:
    """The Rectified Linear Unit (ReLU) function."""
    return np.maximum(0, x)


def _relu_deriv(x: np.ndarray) -> np.ndarray:
    """Derivative of ReLU, with ``relu_deriv(0) = 0.5`` (sub-gradient at kinks)."""
    return (x > 0) + 0.5 * (x == 0)


_SCALE_THRESHOLD = 1e-8


def _scale(y: float, y0: float) -> float:
    """Scale the objective relative to the initial value ``y0``."""
    y = y - y0
    if abs(y0) > _SCALE_THRESHOLD:
        y /= abs(y0)
    return y


def _inv_scale(y_scaled: float, y0: float) -> float:
    """Inverse of :func:`_scale`."""
    if abs(y0) > _SCALE_THRESHOLD:
        y_scaled = y_scaled * abs(y0)
    return y_scaled + y0


class _SurrogateModel:
    """Piecewise-linear ReLU-basis surrogate (vendored, near-verbatim).

    ``m(x) = c0 + c1 . x_lin + sum_k w_k * ReLU(z_k . x + b_k)``. For each
    integer dim, ReLU breakpoints are placed at every level between its
    bounds (plus pairwise cross-dim breakpoints between adjacent integer
    dims), so the piecewise-linear surrogate's kinks — and hence any local
    minimum found by continuous optimisation — land on integer coordinates
    for those dims. Continuous dims get random ReLU bases spanning the box.
    Weights are fit by regularised recursive least squares (RLS), updated
    once per new observation.
    """

    def __init__(self, m: int, c: np.ndarray, W: np.ndarray, b: np.ndarray,
                 reg: float, bounds: Bounds) -> None:
        self.m = m
        self.c = c
        self.W = W
        self.b = b
        self.P = np.diag(np.full(m, 1.0 / reg))  # RLS covariance matrix
        self.bounds = bounds

    @classmethod
    def init(cls, d: int, lb: np.ndarray, ub: np.ndarray, num_int: int,
             rng: np.random.Generator) -> "_SurrogateModel":
        """Build the basis-function set for a ``d``-dim box with the first
        ``num_int`` dims (in permuted order) integer/discrete.

        ``rng`` drives the random continuous-dim basis directions (vendored
        code used the numpy global RNG; this repo threads an explicit
        ``Generator`` for reproducibility without touching global state
        beyond the already-set seeds).
        """
        W: list[np.ndarray] = []
        b: list[float] = []

        # Constant offset basis.
        W.append([0.0] * d)
        b.append(1.0)

        # Single-dim tent bases for each integer/discrete variable.
        for k in range(num_int):
            for i in range(int(lb[k]), int(ub[k]) + 1):
                weights = np.zeros(d)
                if i == lb[k]:
                    weights[k] = 1
                    W.append(weights)
                    b.append(-i)
                elif i == ub[k]:
                    weights[k] = -1
                    W.append(weights)
                    b.append(i)
                else:
                    weights[k] = -1
                    W.append(weights)
                    b.append(i)

                    weights = np.zeros(d)
                    weights[k] = 1
                    W.append(weights)
                    b.append(-i)

        # Pairwise cross bases between adjacent integer/discrete dims.
        for k in range(1, num_int):
            lo = int(lb[k]) - int(ub[k - 1])
            hi = int(ub[k]) - int(lb[k - 1])
            for i in range(lo, hi + 1):
                weights = np.zeros(d)
                if i == lb[k] - ub[k - 1]:
                    weights[k] = 1
                    weights[k - 1] = -1
                    W.append(weights)
                    b.append(-i)
                elif i == ub[k] - lb[k - 1]:
                    weights[k] = -1
                    weights[k - 1] = 1
                    W.append(weights)
                    b.append(i)
                else:
                    weights[k] = -1
                    weights[k - 1] = 1
                    W.append(weights)
                    b.append(i)

                    weights = np.zeros(d)
                    weights[k] = 1
                    weights[k - 1] = -1
                    W.append(weights)
                    b.append(-i)

        int_basis_count = len(b) - 1

        # Random continuous-dependent bases.
        num_cont = d - num_int
        if num_cont > 0:
            W_cont = rng.random((num_cont, d))
            W_cont = (2 * W_cont - 1) / d
            denom = max(num_int, 1)  # guard: upstream assumes num_int >= 1
            for k in range(num_cont):
                signs = np.sign(W_cont[k])
                corner_1 = np.copy(lb)
                corner_2 = np.copy(ub)
                for j in range(d):
                    if signs[j] < 0:
                        corner_1[j] = ub[j]
                        corner_2[j] = lb[j]
                b1 = float(np.dot(W_cont[k], corner_1))
                b2 = float(np.dot(W_cont[k], corner_2))
                n_bases = max(1, math.ceil(int_basis_count / denom)) if int_basis_count > 0 else 20
                for _ in range(n_bases):
                    b_j = (b2 - b1) * float(rng.random()) + b1
                    W.append(W_cont[k])
                    b.append(-b_j)

        W_arr = np.asarray(W, dtype=float)
        b_arr = np.asarray(b, dtype=float)
        m = len(b_arr)

        c = np.zeros(m)
        c[1:int_basis_count + 1] = 1.0  # stimulates convexity on discrete dims

        reg = 1e-8  # noiseless engineering objectives
        return cls(m, c, W_arr, b_arr, reg, Bounds(lb, ub))

    def phi(self, x: np.ndarray) -> np.ndarray:
        z = np.matmul(self.W, x) + self.b
        return _relu(z)

    def phi_deriv(self, x: np.ndarray) -> np.ndarray:
        z = np.matmul(self.W, x) + self.b
        return _relu_deriv(z)

    def update(self, x: np.ndarray, y: float) -> None:
        """Recursive-least-squares weight update on a new (x, y) observation."""
        phi = self.phi(x)
        v = np.matmul(self.P, phi)
        g = v / (1 + np.inner(phi, v))
        self.P -= np.outer(g, v)
        self.c += (y - np.inner(phi, self.c)) * g

    def g(self, x: np.ndarray) -> float:
        return float(np.inner(self.c, self.phi(x)))

    def g_jac(self, x: np.ndarray) -> np.ndarray:
        phi_prime = self.phi_deriv(x)
        W_scaled = phi_prime[:, None] * self.W
        return np.matmul(self.c, W_scaled)

    def minimum(self, x0: np.ndarray) -> np.ndarray:
        """Local minimum of the surrogate from ``x0`` via bounded L-BFGS-B."""
        res = minimize(
            self.g, x0, method="L-BFGS-B", bounds=self.bounds, jac=self.g_jac,
            options={"maxiter": 20, "maxfun": 20},
        )
        return res.x


# ---------------------------------------------------------------------------
# Method-contract wrapper
# ---------------------------------------------------------------------------


class MVRSMBaseline(BaseBaseline):
    """MVRSM: piecewise-linear ReLU-basis surrogate, integer-feasible by
    construction. See module docstring for provenance and adaptation notes.
    """

    surrogate_label = "mvrsm"

    @property
    def name(self) -> str:
        return "mvrsm"

    # ------------------------------------------------------------------
    # Search-space permutation helpers
    # ------------------------------------------------------------------

    def _permutation(self) -> tuple[list[int], int]:
        """Return ``(perm, num_int)``.

        ``perm[new_i] = old_i`` maps a permuted-space index to the original
        ``search_space.variables`` index. Discrete dims (integer ∪
        categorical, ascending original index) come first, continuous dims
        after — matching MVRSM's assumed column layout.
        """
        disc = sorted(self.search_space.integer_dims + self.search_space.categorical_dims)
        cont = list(self.search_space.continuous_dims)
        return disc + cont, len(disc)

    def _bounds(self, perm: list[int]) -> tuple[np.ndarray, np.ndarray]:
        variables = self.search_space.variables
        d = len(perm)
        lb = np.zeros(d)
        ub = np.zeros(d)
        for new_i, old_i in enumerate(perm):
            var = variables[old_i]
            if var.var_type == "categorical":
                lb[new_i] = 0.0
                ub[new_i] = float(len(var.categories) - 1)
            else:
                lo, hi = var.bounds
                lb[new_i] = float(lo)
                ub[new_i] = float(hi)
        return lb, ub

    @staticmethod
    def _to_mvrsm(x_row: Tensor, perm: list[int]) -> np.ndarray:
        x_np = x_row.detach().cpu().numpy().astype(np.float64)
        return x_np[perm].copy()

    @staticmethod
    def _from_mvrsm(x_mv: np.ndarray, perm: list[int], d_orig: int) -> Tensor:
        x_orig = np.empty(d_orig, dtype=np.float64)
        x_orig[perm] = x_mv
        return torch.tensor(x_orig, dtype=torch.float64)

    def _explore(self, x: np.ndarray, lb: np.ndarray, ub: np.ndarray,
                 num_int: int, d: int, rng: np.random.Generator) -> np.ndarray:
        """Perturb ``x`` to avoid getting stuck at the surrogate's local
        minimum (vendored logic: geometric-tailed integer jumps, small
        Gaussian continuous moves scaled by ``1/sqrt(d)``)."""
        x = np.copy(x)
        int_pert_prob = 1.0 / d
        for j in range(num_int):
            r = _random.random()
            direction = _random.getrandbits(1)
            value = x[j]
            while r < int_pert_prob:
                if lb[j] == value < ub[j]:
                    value += 1
                elif lb[j] < value == ub[j]:
                    value -= 1
                elif lb[j] < value < ub[j]:
                    value += 1 if direction else -1
                r *= 2
            x[j] = value

        for j in range(num_int, d):
            value = x[j]
            tries = 0
            while tries < 1000:
                tries += 1
                delta = float(rng.normal()) * (ub[j] - lb[j]) * 0.1 / math.sqrt(d)
                if lb[j] <= value + delta <= ub[j]:
                    x[j] += delta
                    break
            # Fall back to clamping if bounds are pathologically tight.

        np.clip(x, lb, ub, out=x)
        return x

    # ------------------------------------------------------------------
    # Main run loop
    # ------------------------------------------------------------------

    def run(self) -> BOResult:
        np.random.seed(self.seed)
        _random.seed(self.seed)
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        d_orig = self.search_space.dim
        perm, num_int = self._permutation()
        lb, ub = self._bounds(perm)
        d = len(perm)

        model = _SurrogateModel.init(d, lb, ub, num_int, rng)

        t_start = time.perf_counter()
        X_init = shared_init_X(self.search_space, self.n_init, self.seed)

        X_rows: list[Tensor] = []
        y_vals: list[float] = []
        y0: float | None = None
        best_x_mv: np.ndarray | None = None
        best_y_scaled = math.inf

        for i in range(self.n_init):
            x_row = X_init[i]
            y = float(self.objective_fn(x_row))
            X_rows.append(x_row)
            y_vals.append(y)
            if y0 is None:
                y0 = y
            y_scaled = _scale(y, y0)
            x_mv = self._to_mvrsm(x_row, perm)
            model.update(x_mv, y_scaled)
            if y_scaled < best_y_scaled:
                best_y_scaled = y_scaled
                best_x_mv = x_mv.copy()

        log_init(self.wandb_run, list(y_vals), elapsed_s=time.perf_counter() - t_start)
        y_best = min(y_vals)
        assert best_x_mv is not None  # n_init >= 1 always

        for i in range(self.n_iterations):
            next_x_mv = model.minimum(best_x_mv)
            # Round discrete dims. The basis breakpoints sit at every integer
            # level, so the surrogate's local minima already take integer
            # values there; rounding is a defensive snap against solver
            # float slop, not a lossy projection.
            if num_int > 0:
                next_x_mv[:num_int] = np.round(next_x_mv[:num_int])
            next_x_mv = np.clip(next_x_mv, lb, ub)

            # Exploration on every step except the last, so the run ends
            # exactly at the surrogate's exploitation minimum.
            if i < self.n_iterations - 1:
                next_x_mv = self._explore(next_x_mv, lb, ub, num_int, d, rng)

            x_row = self._from_mvrsm(next_x_mv, perm, d_orig)
            y = float(self.objective_fn(x_row))
            X_rows.append(x_row)
            y_vals.append(y)
            y_best = min(y_best, y)

            y_scaled = _scale(y, y0)
            model.update(next_x_mv, y_scaled)
            if y_scaled < best_y_scaled:
                best_y_scaled = y_scaled
                best_x_mv = next_x_mv.copy()

            log_iteration(
                run=self.wandb_run,
                iteration=i + 1,
                y_next=y,
                y_best=y_best,
                n_evals=self.n_init + i + 1,
                elapsed_s=time.perf_counter() - t_start,
                optimal_value=self.optimal_value,
                extra=_x_proposed_extra(x_row),
            )

        X_all = torch.stack(X_rows, dim=0)
        y_all = torch.tensor(y_vals, dtype=torch.float64)
        result = self._make_result(X_all, y_all)
        log_final(self.wandb_run, result, optimal_value=self.optimal_value)
        return result


__all__ = ["MVRSMBaseline"]
