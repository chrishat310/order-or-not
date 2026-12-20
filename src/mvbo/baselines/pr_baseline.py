"""Probabilistic Reparameterization (PR) baseline via BoTorch's mixed pipeline.

Reference: Daulton, Wan, Eriksson, Balandat, Osborne, Bakshy.
*Bayesian Optimization over Discrete and Mixed Spaces via Probabilistic
Reparameterization.* NeurIPS 2022. arXiv:2210.10199.

The original PR places a continuous relaxation (Gumbel-softmax / one-hot
distribution) on each discrete dimension, then optimizes the *expected*
acquisition under that distribution by gradient ascent on the relaxation
parameters (jointly with continuous variables). At suggest time, the
relaxation is sampled to produce a discrete candidate.

This wrapper uses BoTorch's production mixed-domain pipeline as a faithful
proxy:

  - Surrogate: ``MixedSingleTaskGP`` with ``cat_dims`` set to the union of
    integer + categorical indices. BoTorch uses an ordinal-aware mixed
    kernel (Matérn on continuous dims × overlap kernel on discrete dims).
  - Acquisition: ``qLogExpectedImprovement`` (numerically-stable LogEI,
    arxiv:2310.20708) — the standard BoTorch single-objective minimisation
    acquisition.
  - Optimizer: ``optimize_acqf_mixed`` with a ``fixed_features_list``
    enumerating discrete combinations; for each fixed assignment of
    discrete dims, the continuous dims are L-BFGS-optimized. When the
    discrete grid exceeds ``MAX_FIXED_FEATURES``, a Sobol-quasirandom
    subsample is used.

Why this is a fair "PR baseline" stand-in for our mixed-int engineering
benchmarks:

  - The Daulton 2022 PR insight is "do not round after continuous; instead
    use a mixed-domain acquisition that respects the discrete structure."
    BoTorch's ``optimize_acqf_mixed`` is the direct production realisation
    of that insight (see the BoTorch tutorial "Optimization with discrete
    parameters").
  - Our T6/T7 benchmarks have small ordinal-extent integer dims (≤ a few
    hundred levels per dim, ≤ 4 dims), so enumeration / subsampling at 256
    fixed-features dicts gives an effective lower bound on the relaxation
    quality the original PR would achieve.
  - This baseline is registered in the protocol (`docs/comparison_protocol.md`)
    under hypothesis H4, which is *exploratory*, not confirmatory. The
    proxy-vs-original gap is acknowledged there.

If a future thesis section needs a faithful Gumbel-softmax PR, swap
``optimize_acqf_mixed`` for the Daulton 2022 reference implementation
(unreleased as of BoTorch 0.17.2 — community port pending in
``botorch_community.acquisition``).
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
from torch import Tensor

from mvbo.bo_loop import BOResult
from mvbo.utils.logging import log_final, log_init, log_iteration

from .base import BaseBaseline


def _x_proposed_extra(x) -> dict:
    """Flatten a proposal into per-dim ``x_proposed/dim*`` scalars for W&B.

    WITHOUT THIS THE ARM IS FEASIBILITY-UNCORRECTABLE, AND SILENTLY SO.
    ``recompute_feasible_ybest.py`` decodes each proposal from these columns to re-evaluate the
    RAW objective at points it can verify feasible. An arm that omits them is recorded as
    ``missing_cols`` in xpull_errors.csv, its runs are never evaluated, and the patch step
    writes NaN -- which downstream reads as "never found a feasible design".

    That misread nearly reached the paper on 2026-08-25: all 40 ``tpe`` runs on the constrained
    CPC cells came back NaN and a mechanism had been drafted to explain it before the error file
    was read. An audit that day found the same omission in three baselines at once
    (tabpfn_mace, tabpfn_nsga2_mace, pr) -- everything else already had it, and ``bo_loop``
    arms get it via ``build_step_diagnostics`` (utils/logging.py:178). Mirrors smac_baseline.py.
    """
    import torch as _t
    v = x.detach().flatten().tolist() if isinstance(x, _t.Tensor) else list(x)
    return {f"x_proposed/dim{j}": float(u) for j, u in enumerate(v)}


class PRBaseline(BaseBaseline):
    """Mixed-domain BO via BoTorch ``optimize_acqf_mixed`` + ``MixedSingleTaskGP``.

    Conceptually a Probabilistic-Reparameterization-style baseline; uses
    enumeration / Sobol subsampling over the discrete grid in lieu of the
    Gumbel-softmax relaxation in Daulton 2022.
    """

    surrogate_label = "pr_gp"

    # Cap on `fixed_features_list` length passed to `optimize_acqf_mixed`.
    # Beyond this we Sobol-subsample the discrete grid for tractability.
    MAX_FIXED_FEATURES: int = 256
    NUM_RESTARTS: int = 10
    RAW_SAMPLES: int = 256

    # When True, fit the GP with a HEBO-style learnable Kumaraswamy input warp
    # on the *continuous* dimensions (Normalize -> Warp), leaving the ordinal
    # mixed kernel on integer/categorical dims untouched. Subclass-overridable;
    # see `HEBOWarpedPRBaseline`. Default False keeps this baseline identical to
    # the plain Probabilistic-Reparameterization proxy.
    USE_INPUT_WARP: bool = False

    @property
    def name(self) -> str:
        return "pr"

    # ------------------------------------------------------------------
    # Search-space encoding
    # ------------------------------------------------------------------

    def _build_bounds_and_dim_info(
        self,
    ) -> tuple[Tensor, list[int], list[list[float]]]:
        """Return ``(bounds_2xd, cat_dims, discrete_levels)``.

        - ``bounds`` is a ``(2, d)`` tensor of [lo; hi] in original variable
          coordinates. Categoricals encoded as integers in ``[0, n_cats-1]``.
        - ``cat_dims`` is the list of dim indices to treat as discrete in
          ``MixedSingleTaskGP`` and to enumerate in ``fixed_features_list``.
        - ``discrete_levels[k]`` is the sorted list of valid values for the
          k-th entry of ``cat_dims`` (so ``len(cat_dims) == len(discrete_levels)``).
        """
        lows: list[float] = []
        highs: list[float] = []
        cat_dims: list[int] = []
        discrete_levels: list[list[float]] = []
        for i, var in enumerate(self.search_space.variables):
            if var.var_type == "continuous":
                lo, hi = var.bounds
                lows.append(float(lo)); highs.append(float(hi))
            elif var.var_type == "integer":
                lo, hi = var.bounds
                lows.append(float(lo)); highs.append(float(hi))
                cat_dims.append(i)
                discrete_levels.append([float(v) for v in range(int(lo), int(hi) + 1)])
            elif var.var_type == "categorical":
                n_cats = len(var.categories)
                lows.append(0.0); highs.append(float(n_cats - 1))
                cat_dims.append(i)
                discrete_levels.append([float(v) for v in range(n_cats)])
            else:
                raise ValueError(f"Unsupported var_type: {var.var_type}")
        bounds = torch.tensor([lows, highs], dtype=torch.float64)
        return bounds, cat_dims, discrete_levels

    def _build_fixed_features_list(
        self,
        cat_dims: list[int],
        discrete_levels: list[list[float]],
        rng: np.random.Generator,
    ) -> list[dict[int, float]]:
        """Enumerate or Sobol-subsample the discrete grid for ``optimize_acqf_mixed``.

        With cat_dims = [k1, ..., kr] and per-dim level lists of size
        n1, ..., nr, the full grid has ∏ n_i points.  When the product is
        small (≤ ``MAX_FIXED_FEATURES``) we enumerate exhaustively; otherwise
        we draw ``MAX_FIXED_FEATURES`` independent uniform samples (per dim)
        without replacement (deduplicated).
        """
        if len(cat_dims) == 0:
            # Pure-continuous problem: optimize_acqf_mixed still needs a list,
            # so pass a single empty dict — equivalent to plain optimize_acqf.
            return [{}]

        sizes = [len(lvls) for lvls in discrete_levels]
        total = 1
        for s in sizes:
            total *= s
            if total > self.MAX_FIXED_FEATURES:
                break

        if total <= self.MAX_FIXED_FEATURES:
            # Cartesian product
            from itertools import product
            combos = list(product(*discrete_levels))
        else:
            seen: set[tuple[float, ...]] = set()
            combos = []
            tries = 0
            while len(combos) < self.MAX_FIXED_FEATURES and tries < 8 * self.MAX_FIXED_FEATURES:
                tries += 1
                combo = tuple(float(rng.choice(lvls)) for lvls in discrete_levels)
                if combo not in seen:
                    seen.add(combo)
                    combos.append(combo)

        return [{d: float(v) for d, v in zip(cat_dims, combo)} for combo in combos]

    # ------------------------------------------------------------------
    # Init via Sobol
    # ------------------------------------------------------------------

    def _sobol_init(
        self,
        bounds: Tensor,
        cat_dims: list[int],
        discrete_levels: list[list[float]],
    ) -> Tensor:
        from torch.quasirandom import SobolEngine

        d = bounds.shape[1]
        sobol = SobolEngine(d, scramble=True, seed=int(self.seed))
        Xn = sobol.draw(self.n_init).to(torch.float64)
        lo = bounds[0]; hi = bounds[1]
        X = lo + Xn * (hi - lo)
        # Snap discrete dims to nearest valid level.
        for k, dim_idx in enumerate(cat_dims):
            levels = torch.tensor(discrete_levels[k], dtype=torch.float64)
            col = X[:, dim_idx]
            # nearest-level snap
            diffs = (col.unsqueeze(-1) - levels.unsqueeze(0)).abs()
            X[:, dim_idx] = levels[diffs.argmin(dim=-1)]
        return X

    # ------------------------------------------------------------------
    # Optional HEBO-style input warping
    # ------------------------------------------------------------------

    def _maybe_input_transform(self, d: int, cat_dims: list[int]):
        """Build the GP input transform, or ``None`` for the plain PR proxy.

        When ``USE_INPUT_WARP`` is set we attach ``Normalize -> Warp`` on the
        continuous dims only: ``Normalize`` puts them on the unit cube (a
        precondition for the Kumaraswamy CDF), then ``Warp`` applies a
        per-dim learnable Kumaraswamy warp (Cowen-Rivers et al. 2022, "HEBO").
        Integer/categorical dims (``cat_dims``) are excluded so the ordinal
        mixed kernel of ``MixedSingleTaskGP`` is unchanged — this isolates the
        warped-prior factor from MACE / NSGA-II.
        """
        if not self.USE_INPUT_WARP:
            return None
        cont_dims = [i for i in range(d) if i not in set(cat_dims)]
        warp_indices = cont_dims if cont_dims else list(range(d))
        if not warp_indices:
            return None
        from botorch.models.transforms.input import (
            ChainedInputTransform,
            Normalize,
            Warp,
        )
        from gpytorch.priors import LogNormalPrior

        # LogNormal(0, 0.75**0.5) on both concentrations — the BoTorch input-
        # warping tutorial default; keeps the warp near-identity a priori.
        return ChainedInputTransform(
            normalize=Normalize(d=d, indices=warp_indices),
            warp=Warp(
                d=d,
                indices=warp_indices,
                concentration1_prior=LogNormalPrior(0.0, 0.75 ** 0.5),
                concentration0_prior=LogNormalPrior(0.0, 0.75 ** 0.5),
            ),
        )

    # ------------------------------------------------------------------
    # Main run loop
    # ------------------------------------------------------------------

    def run(self) -> BOResult:
        from botorch.acquisition.logei import qLogExpectedImprovement
        from botorch.fit import fit_gpytorch_mll
        from botorch.models.gp_regression_mixed import MixedSingleTaskGP
        from botorch.models.transforms.outcome import Standardize
        from botorch.optim.optimize import optimize_acqf_mixed
        from gpytorch.mlls import ExactMarginalLogLikelihood

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        rng = np.random.default_rng(int(self.seed))

        bounds, cat_dims, discrete_levels = self._build_bounds_and_dim_info()
        d = bounds.shape[1]

        # ---- Init: Sobol over full search space ----
        X_init = self._sobol_init(bounds, cat_dims, discrete_levels)

        t_start = time.perf_counter()
        X_rows: list[Tensor] = []
        y_vals: list[float] = []
        for i in range(self.n_init):
            x = X_init[i]
            y = float(self.objective_fn(x))
            X_rows.append(x); y_vals.append(y)

        log_init(self.wandb_run, list(y_vals), elapsed_s=time.perf_counter() - t_start)

        y_best = min(y_vals)
        fixed_features_list = self._build_fixed_features_list(cat_dims, discrete_levels, rng)

        for i in range(self.n_iterations):
            # elapsed_s is logged cumulatively (from t_start) — it is a W&B step
            # metric, so it must be monotonic, matching the native bo_loop.

            X_obs = torch.stack(X_rows, dim=0)
            y_obs = torch.tensor(y_vals, dtype=torch.float64).unsqueeze(-1)

            # Flip sign for minimisation: qLogEI maximises improvement.
            train_y = -y_obs

            input_transform = self._maybe_input_transform(d, cat_dims)
            try:
                if len(cat_dims) > 0:
                    gp = MixedSingleTaskGP(
                        train_X=X_obs,
                        train_Y=train_y,
                        cat_dims=cat_dims,
                        input_transform=input_transform,
                        outcome_transform=Standardize(m=1),
                    )
                else:
                    from botorch.models import SingleTaskGP
                    gp = SingleTaskGP(
                        train_X=X_obs, train_Y=train_y,
                        input_transform=input_transform,
                        outcome_transform=Standardize(m=1),
                    )
                mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
                fit_gpytorch_mll(mll)
                gp_ok = True
            except Exception:
                gp_ok = False

            if gp_ok:
                acq = qLogExpectedImprovement(model=gp, best_f=float((-y_obs).max()))
                try:
                    cand, _ = optimize_acqf_mixed(
                        acq_function=acq,
                        bounds=bounds,
                        q=1,
                        num_restarts=self.NUM_RESTARTS,
                        raw_samples=self.RAW_SAMPLES,
                        fixed_features_list=fixed_features_list,
                    )
                    x_next = cand.squeeze(0).to(torch.float64)
                    # Defensive snap on discrete dims (BoTorch should already
                    # have honored fixed_features but rounding accumulates).
                    for k, dim_idx in enumerate(cat_dims):
                        levels = torch.tensor(discrete_levels[k], dtype=torch.float64)
                        v = x_next[dim_idx]
                        x_next[dim_idx] = levels[(levels - v).abs().argmin()]
                except Exception:
                    # Acquisition failed — fall back to random within bounds.
                    x_next = self._sobol_init(bounds, cat_dims, discrete_levels)[0]
            else:
                # GP fit failed — random sample.
                x_next = self._sobol_init(bounds, cat_dims, discrete_levels)[0]

            y_next = float(self.objective_fn(x_next))
            X_rows.append(x_next); y_vals.append(y_next)
            y_best = min(y_best, y_next)

            log_iteration(
                run=self.wandb_run,
                iteration=i + 1,
                y_next=y_next,
                y_best=y_best,
                n_evals=self.n_init + i + 1,
                elapsed_s=time.perf_counter() - t_start,
                optimal_value=self.optimal_value,
                extra={"n_fixed_features": float(len(fixed_features_list)),
                       **_x_proposed_extra(x_next)},
            )

        X_all = torch.stack(X_rows, dim=0)
        y_all = torch.tensor(y_vals, dtype=torch.float64)
        result = self._make_result(X_all, y_all)
        log_final(self.wandb_run, result, optimal_value=self.optimal_value)
        return result


class HEBOWarpedPRBaseline(PRBaseline):
    """PR-GP pipeline + a HEBO-style learnable Kumaraswamy input warp.

    Identical to :class:`PRBaseline` (``MixedSingleTaskGP`` + ``qLogEI`` +
    ``optimize_acqf_mixed``) except the GP's continuous dimensions are passed
    through a per-dim learnable Kumaraswamy CDF warp (``Normalize -> Warp``),
    fitted jointly with the GP hyperparameters via the marginal log-likelihood.

    This is the "HEBO + GP + MixedAcqf" arm: it keeps everything BoTorch
    contributes (ordinal mixed kernel, LogEI, mixed-domain acquisition
    optimisation) and adds only HEBO's input-warping "prior". Pairing it with
    :class:`PRBaseline` gives a single-factor ablation of that warped prior,
    holding the acquisition function (LogEI) and the acquisition optimiser
    (``optimize_acqf_mixed``) fixed — in contrast to full HEBO, which also
    swaps in MACE and an NSGA-II inner optimiser.

    Note: HEBO additionally applies a power transform to the objective; that is
    deliberately *not* included here so the only difference vs. ``pr`` is the
    input warp. A ``hebo_pr_full`` variant adding the output transform would be
    a natural follow-up.
    """

    # The label equals the arm name, matching the codebase-wide convention that
    # surrogate_label is the corpus arm name (hebo_gp, rf, ...).
    surrogate_label = "hebo_pr"
    USE_INPUT_WARP = True

    @property
    def name(self) -> str:
        return "hebo_pr"


__all__ = ["HEBOWarpedPRBaseline", "PRBaseline"]
