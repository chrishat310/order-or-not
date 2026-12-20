"""TuRBO-1 (Trust Region BO) baseline for mixed-variable BO.

TuRBO (Eriksson et al., NeurIPS 2019) maintains a single trust region around
the current incumbent, generates candidates inside it, and shrinks / expands
the box based on a success / failure counter. The original paper targeted
high-dim continuous BO; this adapter extends it to mixed-variable problems by:

    - Continuous and integer dims are scaled into the unit cube and treated
      identically inside the TR. Integer dims are rounded at suggest time.
    - Categorical dims (if any) are encoded as integer indices and rounded.
    - GP surrogate is BoTorch's `SingleTaskGP` (Matérn 5/2, ARD lengthscales)
      fit on the in-TR observations only — TuRBO's local-modelling principle.
    - Acquisition is `qExpectedImprovement` with `q=1` over Sobol candidates
      inside the TR. (Original TuRBO uses Thompson sampling; we use qEI for
      simpler, standard BoTorch interop. Both are local within the TR.)

Why this is a relevant baseline for engineering:
    Engineering benchmarks (BoCode `pressure_vessel`, `gear_train`,
    `welded_beam`, `reinforced_concrete_beam`) have continuous + integer/
    ordinal dims and benefit from local trust-region focusing — the BoCode
    surfaces have several local optima TuRBO can refine. MCBO baselines'
    categorical-handling kernels would discard the ordinal information here;
    TuRBO does not, so it is a stronger comparator on these problems.

Reference: Eriksson, Pearce, Gardner, Turner, Poloczek, "Scalable Global
Optimization via Local Bayesian Optimization", NeurIPS 2019.
"""

from __future__ import annotations

import logging
import math
import time

import numpy as np
import torch
from torch import Tensor

from mvbo.bo_loop import BOResult
from mvbo.surrogates.tabpfn_surrogate import TabPFNVersionError
from mvbo.utils.calibration import (
    all_nan_diagnostics,
    gaussian_calibration_diagnostics,
)
from mvbo.utils.logging import log_final, log_init, log_iteration

from .base import BaseBaseline

_logger = logging.getLogger(__name__)


def _turbo_calibration_at(gp, x_proposed_normalised: Tensor, y: float) -> dict[str, float]:
    """Diagnostic suite at the proposed point for TuRBO's local GP.

    The GP was fit on flipped sign (qEI maximises but we minimise), so we
    flip the predictive mean back to the minimisation convention to match
    ``y`` before computing diagnostics.
    """
    if gp is None:
        return all_nan_diagnostics()
    try:
        with torch.no_grad():
            posterior = gp.posterior(x_proposed_normalised.unsqueeze(0))
            mu_flipped = float(posterior.mean.squeeze().item())
            var = float(posterior.variance.squeeze().item())
        mu = -mu_flipped  # undo the -y flip used at fit time
        sigma = math.sqrt(max(var, 1e-12))
        return gaussian_calibration_diagnostics(mu, sigma, y)
    except Exception as exc:  # noqa: BLE001
        _logger.debug("TuRBO calibration diagnostics failed: %s", exc)
        return all_nan_diagnostics()


def _x_proposed_extra(x: Tensor) -> dict[str, float]:
    """Flatten a (d,) tensor into per-dim x_proposed scalars for W&B logging."""
    x_flat = x.flatten().tolist()
    return {f"x_proposed/dim{j}": float(v) for j, v in enumerate(x_flat)}


class TuRBOBaseline(BaseBaseline):
    """TuRBO-1: single trust region with shrink/expand on success/failure."""

    surrogate_label = "turbo_gp"
    surrogate_kind: str = "gp"  # "gp" (default) | "tabpfn" -> TuRBO + bar-EI (Direction-B local search)
    acq: str = "ei"  # "ei" (qLogEI, default) | "ts" (Thompson sampling — canonical TuRBO, GP path only)

    # TuRBO defaults from the original paper
    _length_init: float = 0.8     # initial TR side length, relative to unit cube
    _length_min: float = 0.5 ** 7  # ~0.0078; restart trigger
    _length_max: float = 1.6
    _failure_tolerance_factor: int = 3   # tau_fail = max(4, ceil(d / 3))
    _success_tolerance: int = 10         # tau_succ
    _n_candidates_per_iter: int = 2000   # Sobol candidates inside TR (GP path)
    _n_candidates_tabpfn: int = 512      # fewer for TabPFN: each predict is a transformer forward pass
    # Anisotropic TR via finite-difference surrogate probing (TabPFN path only).
    anisotropic: bool = False            # False -> isotropic box (baseline turbo_tabpfn)
    _probe_delta_frac: float = 0.25      # central-diff step as a fraction of the TR side length
    _probe_warmup: int = 40              # isotropic-shrinkage warm-up n0: beta = min(1, n_obs/n0)
    # Constraint-aware TR scoring (TabPFN path only; CEI-lite Milestone 2).
    # False -> every existing arm keeps its exact current (unconstrained) behaviour;
    # `run()` never reads `last_eval_info` and `_generate_in_tr_tabpfn` never
    # touches `self._constraint_models` (stays `[]`, no GP fits, no extra cost).
    constraint_aware: bool = False

    @property
    def name(self) -> str:
        return "turbo"

    # ------------------------------------------------------------------
    # Search-space encoding
    # ------------------------------------------------------------------

    def _build_bounds_and_dim_info(self) -> tuple[Tensor, list[str], list[int], list[int]]:
        """Return (bounds_2xd, var_types, integer_dims, categorical_dims).

        bounds_2xd: (2, d) Tensor of [lower; upper] in original space (integers
                    use lo, hi; categoricals use 0, n-1; continuous use bounds).
        """
        lows: list[float] = []
        highs: list[float] = []
        var_types: list[str] = []
        integer_dims: list[int] = []
        categorical_dims: list[int] = []
        for i, var in enumerate(self.search_space.variables):
            var_types.append(var.var_type)
            if var.var_type == "continuous":
                lo, hi = var.bounds
                lows.append(float(lo)); highs.append(float(hi))
            elif var.var_type == "integer":
                lo, hi = var.bounds
                lows.append(float(lo)); highs.append(float(hi))
                integer_dims.append(i)
            elif var.var_type == "categorical":
                n_cats = len(var.categories)
                lows.append(0.0); highs.append(float(n_cats - 1))
                categorical_dims.append(i)
            else:
                raise ValueError(f"Unsupported var_type: {var.var_type}")
        bounds = torch.tensor([lows, highs], dtype=torch.float64)
        return bounds, var_types, integer_dims, categorical_dims

    def _project_to_grid(self, x: Tensor, integer_dims: list[int],
                         categorical_dims: list[int], bounds: Tensor) -> Tensor:
        """Round integer + categorical dims to valid lattice values (in-place safe)."""
        x = x.clone()
        # Cast to float64 for arithmetic
        x = x.to(torch.float64)
        for i in integer_dims + categorical_dims:
            lo, hi = float(bounds[0, i]), float(bounds[1, i])
            x[..., i] = torch.clamp(torch.round(x[..., i]), min=lo, max=hi)
        return x

    # ------------------------------------------------------------------
    # Trust-region candidate generation
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize(X: Tensor, bounds: Tensor) -> Tensor:
        """Map to unit cube [0, 1]^d."""
        lo = bounds[0]; hi = bounds[1]
        return (X - lo) / (hi - lo + 1e-12)

    @staticmethod
    def _denormalize(Xn: Tensor, bounds: Tensor) -> Tensor:
        lo = bounds[0]; hi = bounds[1]
        return Xn * (hi - lo) + lo

    def _generate_in_tr(
        self, gp, X_obs: Tensor, y_obs: Tensor, bounds: Tensor,
        length: float, integer_dims: list[int], categorical_dims: list[int],
    ) -> Tensor:
        """Sobol-sample inside TR centred at incumbent, score with qEI, pick best."""
        from botorch.acquisition.logei import qLogExpectedImprovement
        from torch.quasirandom import SobolEngine

        d = bounds.shape[1]
        # Centre = incumbent in NORMALISED space
        Xn_obs = self._normalize(X_obs, bounds)
        best_idx = int(y_obs.argmin())
        centre = Xn_obs[best_idx].clone()

        # ARD lengthscales weight the TR: dims with longer lengthscale → larger
        # local TR. This is the original TuRBO trick.
        try:
            ls = gp.covar_module.base_kernel.lengthscale.detach().squeeze().to(torch.float64)
            if ls.ndim == 0: ls = ls.unsqueeze(0)
            weights = ls / ls.mean()
            weights = (weights / weights.prod().pow(1.0 / d)).clamp(min=0.5, max=2.0)
        except Exception:
            weights = torch.ones(d, dtype=torch.float64)

        side = length * weights
        lo_n = (centre - side / 2.0).clamp(min=0.0, max=1.0)
        hi_n = (centre + side / 2.0).clamp(min=0.0, max=1.0)

        # Sobol candidates inside [lo_n, hi_n]
        sobol = SobolEngine(d, scramble=True, seed=int(self.seed) + int(y_obs.shape[0]))
        Xn_cand = sobol.draw(self._n_candidates_per_iter).to(torch.float64)
        Xn_cand = lo_n + Xn_cand * (hi_n - lo_n)

        # Map back to original space, project integers/cats to grid, re-normalise
        X_cand = self._denormalize(Xn_cand, bounds)
        X_cand = self._project_to_grid(X_cand, integer_dims, categorical_dims, bounds)

        # Select the next candidate. The GP was fit on -y (maximisation), so the
        # "best" candidate is the argmax under whichever acquisition rule we use.
        Xn_cand_proj = self._normalize(X_cand, bounds)
        if self.acq == "ts":
            # Thompson sampling — the canonical TuRBO acquisition. Draw ONE joint
            # posterior sample over the candidates and take its argmax. GP-only:
            # TabPFN's marginal bar predictive exposes no joint posterior to sample
            # a coherent function realisation from, so this path is GP-exclusive
            # (the TabPFN surrogate uses _generate_in_tr_tabpfn, never this method).
            with torch.no_grad():
                sample = gp.posterior(Xn_cand_proj).rsample(torch.Size([1])).reshape(-1)
            best = int(sample.argmax())
        else:
            # qLogEI — numerically-stable LogEI variant (arxiv 2310.20708).
            acq = qLogExpectedImprovement(model=gp, best_f=float((-y_obs).max()))
            with torch.no_grad():
                scores = acq(Xn_cand_proj.unsqueeze(1)).squeeze(-1)
            best = int(scores.argmax())
        return X_cand[best]

    # ------------------------------------------------------------------
    # TabPFN trust-region path (surrogate_kind="tabpfn")
    # ------------------------------------------------------------------

    def _get_tabpfn_surrogate(self):
        """Build (once, reused across iters) a TabPFN-v3 surrogate.

        No surrogate config reaches a baseline, so use the v3-raw defaults
        (backend='tabpfn', n_estimators=8, model_path auto). Device picks CUDA
        when available. Built once so the model weights load a single time.
        """
        if getattr(self, "_tabpfn_surr", None) is None:
            from mvbo.surrogates.tabpfn_surrogate import TabPFNSurrogate
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._tabpfn_surr = TabPFNSurrogate(
                device=device, n_estimators=8, backend="tabpfn",
                use_categorical_features=True,
            )
        return self._tabpfn_surr

    def _probe_weights(
        self, surr, centre: Tensor, bounds: Tensor, length: float, n_obs: int,
    ) -> Tensor:
        """Finite-difference anisotropy weights for the lengthscale-free TabPFN TR.

        Central-difference probe of the surrogate's predictive MEAN at the incumbent:
        ``s_e = |mu(x+δe_e) - mu(x-δe_e)| / (2δ)`` estimates ``|∂_e μ|``; the effective
        lengthscale is ``1/s_e``, volume-normalised (``∏ w_e = 1``), clamped to
        ``[0.5, 2.0]`` and shrunk toward isotropy early (``β = min(1, n_obs/n0)``).
        Queries the SURROGATE only — no objective evaluations; ``2d`` extra
        forward-pass rows per call (cheap vs the 512 candidates). See
        ``turbo.tex`` Sec.~``sec:turbo_anisotropic``.
        """
        d = bounds.shape[1]
        delta = float(min(max(self._probe_delta_frac * float(length), 5e-3), 0.25))
        eye = torch.eye(d, dtype=torch.float64)
        Xp_n = (centre.unsqueeze(0) + delta * eye).clamp(0.0, 1.0)   # (d, d): row e perturbs dim e (+)
        Xm_n = (centre.unsqueeze(0) - delta * eye).clamp(0.0, 1.0)   # (d, d): row e perturbs dim e (-)
        Xprobe = self._denormalize(torch.cat([Xp_n, Xm_n], dim=0), bounds)
        with torch.no_grad():
            mu, _ = surr.predict(Xprobe)
        mu = torch.as_tensor(mu, dtype=torch.float64).reshape(-1)
        step = (Xp_n.diagonal() - Xm_n.diagonal()).clamp_min(1e-6)   # realised 2δ (less if clipped)
        s = ((mu[:d] - mu[d:2 * d]).abs() / step).clamp_min(1e-12)
        ell = 1.0 / s
        lhat = ell / ell.prod().pow(1.0 / d)             # raw normalised eff. lengthscale (for ρ̂)
        beta = min(1.0, float(n_obs) / float(self._probe_warmup))
        w = (1.0 - beta) + beta * lhat.clamp(0.5, 2.0)   # applied TR weight (clamped + shrunk)
        self._last_probe_lhat = lhat.detach().cpu()      # stashed for the per-iteration logger
        self._last_probe_w = w.detach().cpu()
        return w

    def _accumulate_constraint(
        self, G_rows: list[list[float]] | None,
    ) -> list[list[float]] | None:
        """Append the raw constraint vector from the LATEST `objective_fn`
        call to `G_rows` (called right after `X_rows`/`y_vals` are appended,
        so the two stay row-aligned). A no-op identity (returns `G_rows`
        unchanged) whenever not `constraint_aware` -- `self.objective_fn.
        last_eval_info` is never even read for existing arms.

        The moment any evaluation lacks constraints (`last_eval_info` missing,
        or present but its `"constraints"` key is `None`), `G_rows` collapses
        to `None` for the rest of the run: `_fit_constraint_models` then
        leaves `self._constraint_models` at `[]` and the arm behaves exactly
        like the unconstrained parent, no crash. Mirrors the per-objective
        invariant `bo_loop._accumulate_constraint_buffers` relies on
        (`last_eval_info` is either always populated with the same contract,
        or never populated at all).
        """
        if not self.constraint_aware or G_rows is None:
            return G_rows
        info = getattr(self.objective_fn, "last_eval_info", None)
        if info is None or info.get("constraints") is None:
            return None
        G_rows.append([float(v) for v in info["constraints"]])
        return G_rows

    def _fit_constraint_models(
        self, Xn_obs: Tensor, G_obs: Tensor | None, categorical_dims: list[int],
    ) -> None:
        """Fit one `GPSurrogate` per constraint column on the NORMALISED
        observations `Xn_obs` (numerically healthier than raw), target
        standardised per-column (`mvbo.transforms.output_transforms.Standardize`,
        same convention as the objective's own output transform), each wrapped
        in `_StandardizedConstraintModel` (Milestone 1) so `.predict` returns
        RAW constraint units. Mirrors `bo_loop.BayesianOptimizationLoop.
        _build_cei_acquisition`'s fitting loop, but on the TR's normalised X.

        Sets `self._constraint_models` to `[]` (no-op) when not
        `constraint_aware` or there are no constraint observations yet --
        this is the branch every existing (non-CEI) arm takes on every call,
        so it costs one attribute check and no GP fits for them.
        """
        if not self.constraint_aware or G_obs is None or G_obs.numel() == 0:
            self._constraint_models = []
            return

        from mvbo.acquisitions.constrained_ei import _StandardizedConstraintModel
        from mvbo.surrogates.gp_surrogate import GPSurrogate
        from mvbo.transforms.output_transforms import Standardize

        models = []
        for j in range(G_obs.shape[1]):
            g_col = G_obs[:, j].to(torch.float64)
            g_transform = Standardize()
            g_transform.fit(g_col)
            g_col_std = g_transform.transform(g_col)

            cm = GPSurrogate()
            cm.fit(Xn_obs, g_col_std, cat_dims=categorical_dims or None)
            models.append(_StandardizedConstraintModel(cm, g_transform.mean_, g_transform.std_))
        self._constraint_models = models

    def _generate_in_tr_tabpfn(
        self, surr, X_obs: Tensor, y_obs: Tensor, bounds: Tensor,
        length: float, integer_dims: list[int], categorical_dims: list[int],
        G_obs: Tensor | None = None,
    ) -> Tensor:
        """TR candidate generation scored by TabPFN bar-distribution EI.

        Isotropic box by default; if ``self.anisotropic`` the per-dimension side
        lengths are set by a finite-difference probe of the surrogate mean (the
        TabPFN-native replacement for the GP's ARD-lengthscale TR weighting).
        Fewer candidates than the GP path: the local box makes a small Sobol set
        sufficient and each TabPFN predict is an expensive forward pass.

        ``G_obs`` (default ``None``) is the raw constraint matrix, row-aligned
        with ``X_obs``/``y_obs``, used only when ``self._constraint_models`` is
        non-empty (``constraint_aware=True`` and constraints were observed --
        see ``_fit_constraint_models``, called by ``run()`` before this method).
        Every existing (non-CEI) call site passes the default ``None`` and sees
        no behaviour change: ``self._constraint_models`` stays ``[]`` for them,
        so the incumbent and scores below are computed exactly as before.
        """
        from torch.quasirandom import SobolEngine

        from mvbo.acquisitions.constrained_ei import feasibility_probability, feasible_incumbent
        from mvbo.acquisitions.ei import ExpectedImprovement

        d = bounds.shape[1]
        Xn_obs = self._normalize(X_obs, bounds)
        centre = Xn_obs[int(y_obs.argmin())].clone()
        if self.anisotropic:
            w = self._probe_weights(surr, centre, bounds, float(length), int(y_obs.shape[0]))
        else:
            w = torch.ones(d, dtype=torch.float64)
            self._last_probe_w = None
        side = float(length) * w
        lo_n = (centre - side / 2.0).clamp(0.0, 1.0)
        hi_n = (centre + side / 2.0).clamp(0.0, 1.0)
        sobol = SobolEngine(d, scramble=True, seed=int(self.seed) + int(y_obs.shape[0]))
        Xn_cand = sobol.draw(self._n_candidates_tabpfn).to(torch.float64)
        Xn_cand = lo_n + Xn_cand * (hi_n - lo_n)
        X_cand = self._project_to_grid(
            self._denormalize(Xn_cand, bounds), integer_dims, categorical_dims, bounds,
        )
        constraint_models = getattr(self, "_constraint_models", [])
        if constraint_models:
            y_best = feasible_incumbent(y_obs, G_obs)
        else:
            y_best = float(y_obs.min())
        ei = ExpectedImprovement(y_best=y_best, use_bar_distribution=True)
        with torch.no_grad():
            scores = torch.as_tensor(ei(X_cand, surr)).reshape(-1)
        if constraint_models:
            # Predict feasibility at the SAME points EI scored: the normalised
            # PROJECTED candidates `normalize(X_cand)`, not the pre-projection
            # `Xn_cand`. The constraint GPs were fit on `Xn_obs = normalize(X_obs)`
            # (X_obs = actual evaluated, grid-projected points), so scoring at
            # `normalize(X_cand)` keeps EI and feasibility on the identical
            # candidate and matches the fit space (matters on the integer/grid
            # dims, where projection snaps the candidate by up to a grid cell).
            pf = feasibility_probability(self._normalize(X_cand, bounds), constraint_models)
            scores = scores * pf
        return X_cand[int(scores.argmax())]

    # ------------------------------------------------------------------
    # Main run loop
    # ------------------------------------------------------------------

    def run(self) -> BOResult:
        from botorch.fit import fit_gpytorch_mll
        from botorch.models import SingleTaskGP
        from botorch.models.transforms.outcome import Standardize
        from gpytorch.mlls import ExactMarginalLogLikelihood
        from torch.quasirandom import SobolEngine

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        bounds, var_types, integer_dims, categorical_dims = self._build_bounds_and_dim_info()
        d = bounds.shape[1]
        failure_tolerance = max(4, math.ceil(d / self._failure_tolerance_factor))

        # Constraint-aware bookkeeping (CEI-lite Milestone 2). `G_rows` stays
        # `None` for every non-`constraint_aware` arm (default), so
        # `_accumulate_constraint` below is a zero-cost no-op for them --
        # `self.objective_fn.last_eval_info` is never even read.
        self._constraint_models: list = []
        G_rows: list[list[float]] | None = [] if self.constraint_aware else None

        # ---- Init: Sobol over full unit cube ----
        sobol = SobolEngine(d, scramble=True, seed=int(self.seed))
        Xn_init = sobol.draw(self.n_init).to(torch.float64)
        X_init = self._denormalize(Xn_init, bounds)
        X_init = self._project_to_grid(X_init, integer_dims, categorical_dims, bounds)

        t_start = time.perf_counter()
        X_rows: list[Tensor] = []
        y_vals: list[float] = []
        for i in range(self.n_init):
            x = X_init[i]
            y = float(self.objective_fn(x))
            X_rows.append(x); y_vals.append(y)
            G_rows = self._accumulate_constraint(G_rows)

        log_init(self.wandb_run, list(y_vals), elapsed_s=time.perf_counter() - t_start)

        # The acquisition candidate pool on this baseline is a CLASS CONSTANT, not the
        # bo.n_candidates config field: the resolved .hydra/config.yaml carries
        # default.yaml's 2000 and this code path never reads it. Log the number actually
        # drawn, once per run, so the pool is verifiable from the run's own artifacts
        # rather than only by reading the source. Log-only; nothing here is consumed by
        # the optimiser or by the RNG.
        _n_cand_effective = (
            self._n_candidates_tabpfn
            if self.surrogate_kind == "tabpfn"
            else self._n_candidates_per_iter
        )
        _logger.info(
            "TuRBO effective acquisition candidate pool: %d (surrogate_kind=%s); "
            "bo.n_candidates in the resolved config is NOT read by this path",
            _n_cand_effective,
            self.surrogate_kind,
        )

        # TR state
        length = self._length_init
        n_success = 0
        n_failure = 0
        y_best = min(y_vals)

        for i in range(self.n_iterations):
            # elapsed_s is logged cumulatively (from t_start) — it is a W&B step
            # metric, so it must be monotonic, matching the native bo_loop.

            # Fit the surrogate on ALL data; the TR only restricts candidate
            # generation (TuRBO-1). surrogate_kind selects GP (default) or
            # TabPFN-v3 + bar-distribution EI (Direction-B local search).
            X_obs = torch.stack(X_rows, dim=0)
            y_obs = torch.tensor(y_vals, dtype=torch.float64).unsqueeze(-1)
            Xn_obs = self._normalize(X_obs, bounds)
            G_obs = (
                torch.tensor(G_rows, dtype=torch.float64)
                if (self.constraint_aware and G_rows)
                else None
            )
            gp = None

            if self.surrogate_kind == "tabpfn":
                y_flat = y_obs.squeeze(-1)
                # Degenerate target (e.g. heat_exchanger: all init points pinned at
                # the 1e6 penalty -> zero range). TabPFN's bar distribution divides
                # by (borders[-1]-borders[0]) and asserts on a zero-width support, so
                # skip the surrogate and sample randomly inside the TR. The try/except
                # also catches any other TabPFN failure on near-degenerate inputs.
                degenerate = float(y_flat.max() - y_flat.min()) < 1e-9
                if not degenerate:
                    try:
                        surr = self._get_tabpfn_surrogate()
                        surr.fit(X_obs, y_flat, cat_dims=categorical_dims or None)
                        surr._best_f = float(y_flat.min())
                        # Fit here (not inside _generate_in_tr_tabpfn, which stays a
                        # pure scorer). Guarded by the same try/except as the objective
                        # surrogate: a constraint-GP fit failure falls through to the
                        # degenerate/random-in-TR fallback below, same as any other
                        # TabPFN failure -- constraint models are simply unused there.
                        self._fit_constraint_models(Xn_obs, G_obs, categorical_dims)
                        x_next = self._generate_in_tr_tabpfn(
                            surr, X_obs, y_flat, bounds, length,
                            integer_dims, categorical_dims, G_obs=G_obs,
                        )
                    except TabPFNVersionError:
                        # NEVER swallow a model-version violation into the
                        # random-in-TR fallback — that mislabels the whole run.
                        raise
                    except Exception:
                        degenerate = True
                if degenerate:
                    centre = Xn_obs[int(y_flat.argmin())]
                    lo_n = (centre - length / 2.0).clamp(0.0, 1.0)
                    hi_n = (centre + length / 2.0).clamp(0.0, 1.0)
                    Xn_rand = lo_n + torch.rand(d, dtype=torch.float64) * (hi_n - lo_n)
                    x_next = self._project_to_grid(
                        self._denormalize(Xn_rand, bounds),
                        integer_dims, categorical_dims, bounds,
                    )
            else:
                # Flip sign for minimisation → qLogEI maximises
                train_y = -y_obs
                try:
                    gp = SingleTaskGP(Xn_obs, train_y, outcome_transform=Standardize(m=1))
                    mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
                    fit_gpytorch_mll(mll)
                except Exception:
                    # GP fit can fail on singular matrices early on; fall back to
                    # random sampling within the TR for robustness.
                    gp = None

                if gp is not None:
                    x_next = self._generate_in_tr(
                        gp, X_obs, y_obs.squeeze(-1), bounds, length,
                        integer_dims, categorical_dims,
                    )
                else:
                    # Random fallback inside TR
                    centre = Xn_obs[int(y_obs.squeeze(-1).argmin())]
                    lo_n = (centre - length / 2.0).clamp(0.0, 1.0)
                    hi_n = (centre + length / 2.0).clamp(0.0, 1.0)
                    Xn_rand = lo_n + torch.rand(d, dtype=torch.float64) * (hi_n - lo_n)
                    x_next = self._project_to_grid(
                        self._denormalize(Xn_rand, bounds),
                        integer_dims, categorical_dims, bounds,
                    )

            y_next = float(self.objective_fn(x_next))
            X_rows.append(x_next); y_vals.append(y_next)
            G_rows = self._accumulate_constraint(G_rows)

            # Calibration diagnostics at the proposed point (GP path only — the
            # GP is fit on observations 0..i-1, the genuine next-step predictive).
            # TabPFN PIT is not computed in this pilot.
            if self.surrogate_kind == "tabpfn":
                calib_diags = all_nan_diagnostics()
            else:
                xn_next = self._normalize(x_next, bounds)
                calib_diags = _turbo_calibration_at(gp, xn_next, y_next)

            # Success/failure book-keeping. The threshold gates only the TR
            # success counter; the logged best must always track the TRUE
            # running-min (gating it too froze the logged y_best for small-
            # magnitude objectives, e.g. gear_train, under-reporting the
            # trajectory while final/best_y stayed correct).
            if y_next < y_best - 1e-3 * max(1.0, abs(y_best)):
                n_success += 1; n_failure = 0
            else:
                n_failure += 1; n_success = 0
            y_best = min(y_best, y_next)

            if n_success >= self._success_tolerance:
                length = min(length * 2.0, self._length_max)
                n_success = 0
            elif n_failure >= failure_tolerance:
                length = length / 2.0
                n_failure = 0
                if length < self._length_min:
                    # Restart: reset TR around current best
                    length = self._length_init

            extra = _x_proposed_extra(x_next)
            extra["tr_length"] = float(length)
            # Anisotropic-TR probe diagnostics: per-dim applied weight (probe_w) and
            # raw normalised effective lengthscale (probe_lhat, for ρ̂_d = Δ_d/ℓ̂_d).
            # Only emitted on the anisotropic path; nulled afterwards so a degenerate
            # next iteration (no probe) does not log stale values.
            _pw = getattr(self, "_last_probe_w", None)
            if _pw is not None:
                _pl = getattr(self, "_last_probe_lhat", None)
                for _e in range(_pw.numel()):
                    extra[f"probe_w/dim{_e}"] = float(_pw[_e])
                    if _pl is not None:
                        extra[f"probe_lhat/dim{_e}"] = float(_pl[_e])
                self._last_probe_w = None
            for key, val in calib_diags.items():
                extra[f"diagnostics/{key}_at_proposed"] = val

            log_iteration(
                run=self.wandb_run,
                iteration=i + 1,
                y_next=y_next,
                y_best=y_best,
                n_evals=self.n_init + i + 1,
                elapsed_s=time.perf_counter() - t_start,
                optimal_value=self.optimal_value,
                extra=extra,
            )

        X_all = torch.stack(X_rows, dim=0)
        y_all = torch.tensor(y_vals, dtype=torch.float64)
        result = self._make_result(X_all, y_all)
        log_final(self.wandb_run, result, optimal_value=self.optimal_value)
        return result


class TuRBOTabPFNBaseline(TuRBOBaseline):
    """TuRBO-1 with a TabPFN-v3 surrogate + bar-distribution EI.

    Direction-B local search (see ``docs/diagnostic_findings.md`` Finding 11):
    the trust region forces local exploitation, so the optimiser never chases
    the far-away high-uncertainty gaps where TabPFN's predictive reverts to a
    broad prior (the "explores forever, won't commit" failure — e.g. euler).
    Trusts the surrogate's locally-accurate mean; ignores its unreliable global
    uncertainty (which the oracle/ACI work showed is not the rank lever).

    Identical TR machinery (shrink/expand/restart, integer rounding) as the GP
    parent; only the surrogate fit and the in-TR acquisition differ. Isotropic
    TR for now (no ARD lengthscales); fANOVA-importance weighting is the next
    refinement, especially for high-d (keane_bump).
    """

    surrogate_label = "turbo_tabpfn"
    surrogate_kind = "tabpfn"
    family = "pfn"

    @property
    def name(self) -> str:
        return "turbo_tabpfn"


class TuRBOTabPFNAnisoBaseline(TuRBOTabPFNBaseline):
    """turbo_tabpfn with an ANISOTROPIC trust region.

    Per-dimension TR side lengths are set by a finite-difference probe of the
    surrogate's predictive mean (`_probe_weights`) — the TabPFN-native substitute
    for the GP's ARD-lengthscale TR weighting that the isotropic parent cannot
    compute. Query-only (no objective evaluations); ~2d extra forward-pass rows
    per iteration. See docs/brainstorm_anisotropic_tr_pfn.md and turbo.tex
    Sec. sec:turbo_anisotropic.
    """

    surrogate_label = "turbo_tabpfn_aniso"
    anisotropic = True

    @property
    def name(self) -> str:
        return "turbo_tabpfn_aniso"


class TuRBOTSBaseline(TuRBOBaseline):
    """Canonical TuRBO-1 with a GP surrogate and Thompson-sampling acquisition.

    Reference baseline: the EI-based ``turbo_gp`` swaps TuRBO's original Thompson
    sampling for qLogEI so the GP and TabPFN arms are acquisition-matched (TabPFN
    cannot do TS — no joint posterior). This arm restores the canonical TS rule on
    the GP path, so a TS-vs-EI check confirms the EI substitution does not handicap
    the GP TuRBO baseline. GP-only; identical TR machinery otherwise.
    """

    surrogate_label = "turbo_gp_ts"
    surrogate_kind = "gp"
    acq = "ts"

    @property
    def name(self) -> str:
        return "turbo_ts"


class TuRBOMBaseline(TuRBOBaseline):
    """TuRBO-m: m parallel trust regions with a Thompson-sampling bandit allocation.

    Canonical TuRBO (Eriksson 2019) maintains m independent trust regions, each
    with its own local GP and data. At every step it draws a posterior (Thompson)
    sample from each region's GP and evaluates the candidate with the best sampled
    value globally — an implicit multi-armed bandit that concentrates budget on the
    most promising region while keeping global coverage through the other regions.
    This is the global+local hybrid TuRBO-1 lacks: stronger on multimodal /
    global-search problems (finding a rare feasible region, searching a
    combinatorial grid) — i.e. exactly where the single-region turbo fails
    (gear_train, cantilever_beam).

    Two allocation modes: ``ts`` (Thompson sampling — the canonical bandit, GP-only,
    needs a joint posterior TabPFN's marginal bar predictive cannot supply) and
    ``ei`` (allocate to the region whose best candidate has the highest Expected
    Improvement over the GLOBAL incumbent — works for both GP and TabPFN, keeping
    the two surrogate arms acquisition-matched, exactly like turbo_gp/turbo_tabpfn).

    Budget-fair: each region is seeded with ``n_init // m`` Sobol points so the
    init phase uses ~n_init total, and the loop runs ``n_iterations`` sequential
    evaluations — total evals match the single-region arms. Soft restart: a region
    whose TR shrinks below ``_length_min`` resets its side length to
    ``_length_init`` (keeping its data), so no extra evaluations are spent.
    """

    surrogate_label = "turbo_gp_m"
    surrogate_kind = "gp"
    n_trust_regions: int = 5
    allocation: str = "ts"  # "ts" (Thompson sampling, GP-only) | "ei" (EI over global incumbent — GP or TabPFN)

    @property
    def name(self) -> str:
        return "turbo_m"

    def _fit_gp(self, Xr: Tensor, yr: Tensor, bounds: Tensor):
        from botorch.fit import fit_gpytorch_mll
        from botorch.models import SingleTaskGP
        from botorch.models.transforms.outcome import Standardize
        from gpytorch.mlls import ExactMarginalLogLikelihood

        try:
            gp = SingleTaskGP(self._normalize(Xr, bounds), (-yr).unsqueeze(-1),
                              outcome_transform=Standardize(m=1))
            fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
            return gp
        except Exception:
            return None

    def _propose_ts(self, gp, Xr, yr, bounds, length, integer_dims, categorical_dims):
        """Region candidate by Thompson sampling. Returns (x_next, ts_value), the
        sampled objective in -y (maximisation) space — comparable across regions
        because Standardize un-transforms the posterior back to original units."""
        from torch.quasirandom import SobolEngine

        d = bounds.shape[1]
        Xn = self._normalize(Xr, bounds)
        centre = Xn[int(yr.argmin())].clone()
        try:
            ls = gp.covar_module.base_kernel.lengthscale.detach().squeeze().to(torch.float64)
            if ls.ndim == 0:
                ls = ls.unsqueeze(0)
            w = ls / ls.mean()
            w = (w / w.prod().pow(1.0 / d)).clamp(min=0.5, max=2.0)
        except Exception:
            w = torch.ones(d, dtype=torch.float64)
        side = length * w
        lo = (centre - side / 2.0).clamp(min=0.0, max=1.0)
        hi = (centre + side / 2.0).clamp(min=0.0, max=1.0)
        sob = SobolEngine(d, scramble=True, seed=int(self.seed) + int(yr.shape[0]))
        Xc = lo + sob.draw(self._n_candidates_per_iter).to(torch.float64) * (hi - lo)
        Xo = self._project_to_grid(self._denormalize(Xc, bounds), integer_dims, categorical_dims, bounds)
        with torch.no_grad():
            samp = gp.posterior(self._normalize(Xo, bounds)).rsample(torch.Size([1])).reshape(-1)
        b = int(samp.argmax())
        return Xo[b], float(samp[b])

    def _random_in_region(self, centre_n, bounds, length, integer_dims, categorical_dims):
        d = bounds.shape[1]
        lo = (centre_n - length / 2.0).clamp(min=0.0, max=1.0)
        hi = (centre_n + length / 2.0).clamp(min=0.0, max=1.0)
        Xn = lo + torch.rand(d, dtype=torch.float64) * (hi - lo)
        return self._project_to_grid(self._denormalize(Xn, bounds), integer_dims, categorical_dims, bounds)

    def _fit_region(self, Xr, yr, bounds, categorical_dims):
        """Fit the region's local surrogate (GP or TabPFN). Returns None on a
        degenerate (zero-range) target or any fit failure."""
        if self.surrogate_kind == "tabpfn":
            if float(yr.max() - yr.min()) < 1e-9:
                return None
            try:
                surr = self._get_tabpfn_surrogate()
                surr.fit(Xr, yr, cat_dims=categorical_dims or None)
                surr._best_f = float(yr.min())
                return surr
            except Exception:
                return None
        return self._fit_gp(Xr, yr, bounds)

    def _propose_region(self, surr, Xr, yr, bounds, length, integer_dims, categorical_dims, global_best):
        """Propose the region's candidate + an allocation score (higher = more
        promising). allocation='ts' draws a GP posterior sample (GP-only);
        allocation='ei' scores the best candidate's Expected Improvement over the
        GLOBAL incumbent (comparable across regions; works for GP and TabPFN)."""
        from torch.quasirandom import SobolEngine

        d = bounds.shape[1]
        centre = self._normalize(Xr, bounds)[int(yr.argmin())].clone()
        if self.surrogate_kind == "gp":
            try:
                ls = surr.covar_module.base_kernel.lengthscale.detach().squeeze().to(torch.float64)
                if ls.ndim == 0:
                    ls = ls.unsqueeze(0)
                w = ls / ls.mean()
                w = (w / w.prod().pow(1.0 / d)).clamp(min=0.5, max=2.0)
            except Exception:
                w = torch.ones(d, dtype=torch.float64)
            n_cand = self._n_candidates_per_iter
        else:
            w = torch.ones(d, dtype=torch.float64)  # isotropic — TabPFN has no ARD
            n_cand = self._n_candidates_tabpfn
        side = length * w
        lo = (centre - side / 2.0).clamp(min=0.0, max=1.0)
        hi = (centre + side / 2.0).clamp(min=0.0, max=1.0)
        sob = SobolEngine(d, scramble=True, seed=int(self.seed) + int(yr.shape[0]))
        Xc = lo + sob.draw(n_cand).to(torch.float64) * (hi - lo)
        Xo = self._project_to_grid(self._denormalize(Xc, bounds), integer_dims, categorical_dims, bounds)

        if self.allocation == "ts":
            with torch.no_grad():
                samp = surr.posterior(self._normalize(Xo, bounds)).rsample(torch.Size([1])).reshape(-1)
            b = int(samp.argmax())
            return Xo[b], float(samp[b])

        # EI over the GLOBAL incumbent — comparable across regions, surrogate-agnostic.
        if self.surrogate_kind == "gp":
            from botorch.acquisition.logei import qLogExpectedImprovement
            acq = qLogExpectedImprovement(model=surr, best_f=float(-global_best))
            with torch.no_grad():
                sc = acq(self._normalize(Xo, bounds).unsqueeze(1)).squeeze(-1)
        else:
            from mvbo.acquisitions.ei import ExpectedImprovement
            ei = ExpectedImprovement(y_best=float(global_best), use_bar_distribution=True)
            with torch.no_grad():
                sc = torch.as_tensor(ei(Xo, surr)).reshape(-1)
        b = int(sc.argmax())
        return Xo[b], float(sc[b])

    def run(self) -> BOResult:
        from torch.quasirandom import SobolEngine

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        bounds, var_types, integer_dims, categorical_dims = self._build_bounds_and_dim_info()
        d = bounds.shape[1]
        m = int(self.n_trust_regions)
        failure_tolerance = max(4, math.ceil(d / self._failure_tolerance_factor))

        t_start = time.perf_counter()
        X_rows: list[Tensor] = []
        y_vals: list[float] = []

        # ---- Init: each region gets its own Sobol batch (~n_init total) ----
        n_per = max(2, self.n_init // m)
        regions = []
        sob = SobolEngine(d, scramble=True, seed=int(self.seed))
        for r in range(m):
            Xn_r = sob.draw(n_per).to(torch.float64)
            X_r = self._project_to_grid(self._denormalize(Xn_r, bounds), integer_dims, categorical_dims, bounds)
            idx = []
            for j in range(n_per):
                x = X_r[j]
                y = float(self.objective_fn(x))
                X_rows.append(x); y_vals.append(y); idx.append(len(y_vals) - 1)
            regions.append({"idx": idx, "length": self._length_init, "ns": 0, "nf": 0})

        log_init(self.wandb_run, list(y_vals), elapsed_s=time.perf_counter() - t_start)
        y_best = min(y_vals)

        for i in range(self.n_iterations):
            # Per region: fit local surrogate, propose a candidate + allocation score.
            proposals = []  # (region, x_next, score, surrogate)
            for r, reg in enumerate(regions):
                idx = reg["idx"]
                Xr = torch.stack([X_rows[k] for k in idx], dim=0)
                yr = torch.tensor([y_vals[k] for k in idx], dtype=torch.float64)
                surr = self._fit_region(Xr, yr, bounds, categorical_dims)
                if surr is None:
                    centre_n = self._normalize(Xr, bounds)[int(yr.argmin())]
                    x_next = self._random_in_region(centre_n, bounds, reg["length"], integer_dims, categorical_dims)
                    score = float(-yr.min())  # incumbent keeps the region in contention
                else:
                    x_next, score = self._propose_region(
                        surr, Xr, yr, bounds, reg["length"], integer_dims, categorical_dims, y_best)
                proposals.append((r, x_next, score, surr))

            # Implicit bandit: evaluate the region with the best allocation score.
            r_star, x_next, _score, surr_star = max(proposals, key=lambda p: p[2])
            y_next = float(self.objective_fn(x_next))
            X_rows.append(x_next); y_vals.append(y_next)
            reg = regions[r_star]
            reg_best_prev = min(y_vals[k] for k in reg["idx"])
            reg["idx"].append(len(y_vals) - 1)

            # Per-region success/failure + soft restart
            if y_next < reg_best_prev - 1e-3 * max(1.0, abs(reg_best_prev)):
                reg["ns"] += 1; reg["nf"] = 0
            else:
                reg["nf"] += 1; reg["ns"] = 0
            if reg["ns"] >= self._success_tolerance:
                reg["length"] = min(reg["length"] * 2.0, self._length_max); reg["ns"] = 0
            elif reg["nf"] >= failure_tolerance:
                reg["length"] = reg["length"] / 2.0; reg["nf"] = 0
                if reg["length"] < self._length_min:
                    reg["length"] = self._length_init  # soft restart
            if y_next < y_best:
                y_best = y_next

            if self.surrogate_kind == "gp" and surr_star is not None:
                calib = _turbo_calibration_at(surr_star, self._normalize(x_next, bounds), y_next)
            else:
                calib = all_nan_diagnostics()
            extra = _x_proposed_extra(x_next)
            extra["tr_length"] = float(reg["length"])
            extra["tr_region"] = float(r_star)
            for key, val in calib.items():
                extra[f"diagnostics/{key}_at_proposed"] = val

            log_iteration(
                run=self.wandb_run,
                iteration=i + 1,
                y_next=y_next,
                y_best=y_best,
                n_evals=len(y_vals),
                elapsed_s=time.perf_counter() - t_start,
                optimal_value=self.optimal_value,
                extra=extra,
            )

        X_all = torch.stack(X_rows, dim=0)
        y_all = torch.tensor(y_vals, dtype=torch.float64)
        result = self._make_result(X_all, y_all)
        log_final(self.wandb_run, result, optimal_value=self.optimal_value)
        return result


class TuRBOMEIBaseline(TuRBOMBaseline):
    """TuRBO-m (GP) with EI allocation — the acquisition-matched counterpart of the
    TabPFN TuRBO-m. Same m-region machinery as ``turbo_m`` but allocates by Expected
    Improvement over the global incumbent instead of Thompson sampling, so the GP and
    TabPFN TuRBO-m arms differ only in the surrogate (clean surrogate comparison)."""

    surrogate_label = "turbo_gp_m_ei"
    surrogate_kind = "gp"
    allocation = "ei"

    @property
    def name(self) -> str:
        return "turbo_m_ei"


class TuRBOTabPFNMBaseline(TuRBOMBaseline):
    """TuRBO-m with a TabPFN-v3 surrogate and EI allocation.

    The foundation-model TuRBO-m: m local TabPFN regions, allocated by bar-distribution
    EI over the global incumbent (TS is unavailable — TabPFN's marginal predictive has
    no joint posterior). Pairs with ``turbo_m_ei`` (GP, same EI allocation) for a clean
    surrogate-only comparison, and tests whether the global+local hybrid recovers the
    single-region TabPFN turbo's failures on global-search problems."""

    surrogate_label = "turbo_tabpfn_m"
    surrogate_kind = "tabpfn"
    family = "pfn"
    allocation = "ei"

    @property
    def name(self) -> str:
        return "turbo_tabpfn_m"


class TuRBOTabPFNCEIBaseline(TuRBOTabPFNBaseline):
    """turbo_tabpfn with feasibility-weighted EI (EI × ∏ P(g_j ≤ 0), GP
    constraint models). Pairs 1:1 with turbo_tabpfn (same TR machinery); the
    only difference is proper constraint handling vs the fixed penalty."""

    surrogate_label = "turbo_tabpfn_cei"
    constraint_aware = True

    @property
    def name(self) -> str:
        return "turbo_tabpfn_cei"


__all__ = [
    "TuRBOBaseline",
    "TuRBOTabPFNBaseline",
    "TuRBOTabPFNCEIBaseline",
    "TuRBOTSBaseline",
    "TuRBOMBaseline",
    "TuRBOMEIBaseline",
    "TuRBOTabPFNMBaseline",
]
