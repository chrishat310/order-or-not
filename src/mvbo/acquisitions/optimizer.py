"""Acquisition function optimizer.

Supports multiple optimization strategies:
1. Sampling-based: Sobol or random candidate sampling + evaluation
2. Gradient-based local optimization for continuous dimensions
3. BoTorch native: optimize_acqf and optimize_acqf_mixed
"""

from __future__ import annotations

from typing import Callable

import torch
from torch.quasirandom import SobolEngine

from mvbo.surrogates.base import BaseSurrogate
from mvbo.utils.search_space import MixedVariableSearchSpace


class AcquisitionOptimizer:
    """Maximise an acquisition function over the search space.

    Strategies:
        Sampling-based:
            1. Draw `n_candidates` points from Sobol or random sampler.
            2. Evaluate acquisition at all candidates.
            3. Return best point(s).
        Gradient-based:
            1. Start local search from good sampled points.
            2. Optimize continuous dimensions with Adam.
        BoTorch native:
            1. Use botorch.optim.optimize_acqf for direct continuous optimization.
            2. Use botorch.optim.optimize_acqf_mixed for categorical enumeration.
    """

    def __init__(
        self,
        n_candidates: int = 2000,
        sampler: str = "sobol",
        seed: int | None = None,
        # NOTE (2026-07-08): these three defaults were changed from 32/8/4 to
        # 64/32/8. Historically they were stored on self but NEVER forwarded
        # to pr_score_optimize (see the dispatch fix below), so the already-
        # benched `pr_score` arm actually ran at pr_score_optimize's own
        # function defaults (64/32/8) regardless of what was passed here.
        # Changing the defaults to 64/32/8 (and now actually wiring them
        # through) preserves that historical effective budget exactly.
        pr_score_n_steps: int = 64,
        pr_score_n_samples: int = 32,
        pr_score_n_cont_candidates: int = 8,
        pr_score_entropy_coef: float = 0.0,
        pr_score_temp_floor: float | None = None,
        pr_score_tr_hamming_radius: int | None = None,
        pr_score_tr_cont_length: float | None = None,
    ) -> None:
        """
        Args:
            n_candidates: Number of candidates for sampling or raw_samples for BoTorch optimization.
            sampler: Optimization strategy. One of:
                - "sobol": Sobol sampling + greedy selection
                - "random": Random sampling + greedy selection
                - "gradient": Gradient-based local optimization from sampled starts
                - "botorch": BoTorch optimize_acqf (or alias path for direct BoTorch routing)
                - "botorch_acqf": Backward-compatible alias for direct BoTorch routing
                - "botorch_mixed": BoTorch optimize_acqf_mixed
                - "pr_score": Score-function Probabilistic Reparameterization (REINFORCE)
                  over a product-Categorical on the discrete dims, on-vertex only.
                  See mvbo.acquisitions.pr_reparam.pr_score_optimize.
                - "pr_score_tr": Same as "pr_score" but restricted to a Hamming ball
                  (radius pr_score_tr_hamming_radius) around `incumbent` on the discrete
                  dims, plus an optional continuous box (pr_score_tr_cont_length) around
                  it. See mvbo.acquisitions.pr_reparam.pr_score_optimize.
            seed: Optional random seed for reproducibility.
            pr_score_n_steps: REINFORCE gradient steps (pr_score / pr_score_tr only).
                Default 64 is the true historical effective value (see NOTE above).
            pr_score_n_samples: Discrete configs sampled per REINFORCE step
                (pr_score / pr_score_tr only).
            pr_score_n_cont_candidates: Sobol continuous candidates per discrete config
                per step (pr_score / pr_score_tr only).
            pr_score_entropy_coef: Entropy-regularization coefficient passed to
                pr_score_optimize (pr_score / pr_score_tr only). 0.0 (default) disables it.
            pr_score_temp_floor: Optional softmax-temperature floor passed to
                pr_score_optimize (pr_score / pr_score_tr only). None (default) disables it.
            pr_score_tr_hamming_radius: Hamming-ball radius for "pr_score_tr" (ignored by
                plain "pr_score"). None (default) leaves "pr_score_tr" unusable until set.
            pr_score_tr_cont_length: Continuous trust-region box length (fraction of full
                range) for "pr_score_tr" (ignored by plain "pr_score").
        """
        self.n_candidates = n_candidates
        if sampler not in {
            "sobol",
            "random",
            "gradient",
            "botorch",
            "botorch_acqf",
            "botorch_mixed",
            "pr_score",
            "pr_score_tr",
        }:
            raise ValueError(
                f"Unknown sampler: {sampler!r}. Expected 'sobol', 'random', 'gradient', "
                "'botorch', 'botorch_acqf', 'botorch_mixed', 'pr_score', or 'pr_score_tr'."
            )
        self.sampler = sampler
        self.seed = seed
        self.pr_score_n_steps = pr_score_n_steps
        self.pr_score_n_samples = pr_score_n_samples
        self.pr_score_n_cont_candidates = pr_score_n_cont_candidates
        self.pr_score_entropy_coef = pr_score_entropy_coef
        self.pr_score_temp_floor = pr_score_temp_floor
        self.pr_score_tr_hamming_radius = pr_score_tr_hamming_radius
        self.pr_score_tr_cont_length = pr_score_tr_cont_length
        self._sample_call_count = 0

    def _project_mixed_point(
        self,
        X: torch.Tensor,
        search_space: MixedVariableSearchSpace,
        anchor: torch.Tensor,
    ) -> torch.Tensor:
        """Project to valid mixed-variable domain while keeping discrete dims fixed."""
        cols: list[torch.Tensor] = []
        for i, var in enumerate(search_space.variables):
            if var.var_type == "continuous":
                lo, hi = var.bounds
                col = X[:, i].clamp(lo, hi)
            elif var.var_type == "integer":
                lo, hi = int(var.bounds[0]), int(var.bounds[1])
                col = anchor[:, i].round().clamp(lo, hi)
            else:
                n_cats = len(var.categories)
                col = anchor[:, i].round().clamp(0, n_cats - 1)
            cols.append(col)
        return torch.stack(cols, dim=1)

    def _optimize_with_gradients(
        self,
        acquisition_fn: Callable[[torch.Tensor, BaseSurrogate], torch.Tensor],
        surrogate: BaseSurrogate,
        search_space: MixedVariableSearchSpace,
        batch_size: int,
    ) -> torch.Tensor:
        """Optimize acquisition by gradient ascent on continuous dimensions."""
        candidates = self._sample_candidates(search_space)
        with torch.no_grad():
            acq_values = acquisition_fn(candidates, surrogate).reshape(-1)

        n_starts = min(candidates.shape[0], max(8, min(32, batch_size * 8)))
        start_idx = acq_values.topk(k=n_starts).indices
        starts = candidates[start_idx]

        if not search_space.continuous_dims:
            top_idx = acq_values.topk(k=min(batch_size, candidates.shape[0])).indices
            return candidates[top_idx]

        optimized_points: list[torch.Tensor] = []
        optimized_scores: list[torch.Tensor] = []

        for i in range(starts.shape[0]):
            anchor = starts[i : i + 1].clone().detach()
            x = anchor.clone().detach().requires_grad_(True)
            opt = torch.optim.Adam([x], lr=0.05)

            for _ in range(40):
                opt.zero_grad(set_to_none=True)
                x_proj = self._project_mixed_point(x, search_space, anchor)
                acq_val = acquisition_fn(x_proj, surrogate).reshape(-1).mean()
                (-acq_val).backward()

                if x.grad is not None:
                    for j, var in enumerate(search_space.variables):
                        if var.var_type != "continuous":
                            x.grad[:, j] = 0.0

                opt.step()
                with torch.no_grad():
                    for j in search_space.continuous_dims:
                        lo, hi = search_space.variables[j].bounds
                        x[:, j].clamp_(lo, hi)

            with torch.no_grad():
                x_final = self._project_mixed_point(x, search_space, anchor).detach()
                score = acquisition_fn(x_final, surrogate).reshape(-1)[0]

            optimized_points.append(x_final.squeeze(0))
            optimized_scores.append(score)

        all_points = torch.stack(optimized_points, dim=0)
        all_scores = torch.stack(optimized_scores, dim=0)
        top_idx = all_scores.topk(k=min(batch_size, all_points.shape[0])).indices
        return all_points[top_idx]

    def _next_seed(self) -> int | None:
        """Return a deterministic but advancing seed across optimize calls."""
        if self.seed is None:
            return None
        return self.seed + self._sample_call_count

    def _sample_candidates(self, search_space: MixedVariableSearchSpace) -> torch.Tensor:
        if self.sampler == "random":
            self._sample_call_count += 1
            return search_space.sample_random(self.n_candidates)

        sobol_seed = self._next_seed()
        if sobol_seed is not None:
            engine = SobolEngine(dimension=search_space.dim, scramble=True, seed=sobol_seed)
        else:
            engine = SobolEngine(dimension=search_space.dim, scramble=True)

        X_unit = engine.draw(self.n_candidates).to(torch.float64)
        self._sample_call_count += 1
        X = torch.zeros_like(X_unit)
        for i, var in enumerate(search_space.variables):
            if var.var_type == "continuous":
                lo, hi = var.bounds
                X[:, i] = X_unit[:, i] * (hi - lo) + lo
            elif var.var_type == "integer":
                lo, hi = int(var.bounds[0]), int(var.bounds[1])
                vals = X_unit[:, i] * (hi - lo) + lo
                X[:, i] = vals.round().clamp(lo, hi)
            elif var.var_type == "categorical":
                n_cats = len(var.categories)
                vals = (X_unit[:, i] * n_cats).floor().clamp(0, n_cats - 1)
                X[:, i] = vals

        return search_space.clamp(X)

    def optimize(
        self,
        acquisition_fn: Callable[[torch.Tensor, BaseSurrogate], torch.Tensor],
        surrogate: BaseSurrogate,
        search_space: MixedVariableSearchSpace,
        batch_size: int = 1,
        botorch_acqf: object | None = None,
        botorch_bounds: torch.Tensor | None = None,
        fixed_features_list: list[dict[int, float]] | None = None,
        incumbent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Find the point(s) maximising the acquisition function.

        Args:
            acquisition_fn: Callable(X, surrogate) -> (m,) acquisition values.
            surrogate: Fitted surrogate model.
            search_space: Defines the feasible region and sampling distribution.
            batch_size: Number of candidates to return (greedy sequential batching).
            botorch_acqf: BoTorch acquisition function object (required for botorch samplers).
            botorch_bounds: (2, d) bounds tensor for BoTorch (required for botorch samplers).
            fixed_features_list: List of fixed categorical assignments for botorch_mixed.
            incumbent: Optional RAW-space best-so-far config, shape (d,). Only consumed
                by sampler="pr_score_tr" (the Hamming-ball trust region is centred on
                it); every other sampler ignores it.

        Returns:
            (batch_size, d) tensor of recommended next evaluation points.
        """
        if self.sampler == "gradient":
            return self._optimize_with_gradients(
                acquisition_fn=acquisition_fn,
                surrogate=surrogate,
                search_space=search_space,
                batch_size=batch_size,
            )

        if self.sampler in {"botorch", "botorch_acqf"}:
            return self._optimize_botorch(
                botorch_acqf=botorch_acqf,
                botorch_bounds=botorch_bounds,
                batch_size=batch_size,
                fixed_features_list=fixed_features_list,
            )

        if self.sampler == "botorch_mixed":
            return self._optimize_botorch_mixed(
                botorch_acqf=botorch_acqf,
                botorch_bounds=botorch_bounds,
                fixed_features_list=fixed_features_list,
                batch_size=batch_size,
            )

        if self.sampler in {"pr_score", "pr_score_tr"}:
            from mvbo.acquisitions.pr_reparam import pr_score_optimize  # noqa: PLC0415

            tr_kwargs: dict = {}
            if self.sampler == "pr_score_tr":
                tr_kwargs = dict(
                    incumbent=incumbent,
                    tr_hamming_radius=self.pr_score_tr_hamming_radius,
                    tr_cont_length=self.pr_score_tr_cont_length,
                )
            return pr_score_optimize(
                acquisition_fn=acquisition_fn,
                surrogate=surrogate,
                search_space=search_space,
                batch_size=batch_size,
                n_steps=self.pr_score_n_steps,
                n_samples=self.pr_score_n_samples,
                n_cont_candidates=self.pr_score_n_cont_candidates,
                entropy_coef=self.pr_score_entropy_coef,
                temp_floor=self.pr_score_temp_floor,
                seed=self._next_seed(),
                **tr_kwargs,
            )

        candidates = self._sample_candidates(search_space)

        with torch.no_grad():
            acq_values = acquisition_fn(candidates, surrogate)  # (n_candidates,)

        if batch_size == 1:
            best_idx = acq_values.argmax()
            return candidates[best_idx].unsqueeze(0)

        top_indices = acq_values.topk(k=min(batch_size, candidates.shape[0])).indices
        return candidates[top_indices]

    def _optimize_botorch(
        self,
        botorch_acqf: object,
        botorch_bounds: torch.Tensor,
        batch_size: int = 1,
        fixed_features_list: list[dict[int, float]] | None = None,
    ) -> torch.Tensor:
        """Optimize using BoTorch's optimize_acqf for direct continuous optimization."""
        if botorch_acqf is None or botorch_bounds is None:
            raise ValueError("botorch sampler requires botorch_acqf and botorch_bounds.")

        from botorch.optim.optimize import optimize_acqf, optimize_acqf_mixed

        if fixed_features_list:
            candidates, _ = optimize_acqf_mixed(
                acq_function=botorch_acqf,
                bounds=botorch_bounds,
                q=batch_size,
                num_restarts=min(10, max(1, len(fixed_features_list))),
                fixed_features_list=fixed_features_list,
                raw_samples=self.n_candidates,
                options={"batch_limit": 5, "maxiter": 100},
            )
        else:
            candidates, _ = optimize_acqf(
                acq_function=botorch_acqf,
                bounds=botorch_bounds,
                q=batch_size,
                num_restarts=min(10, max(1, self.n_candidates // 100)),
                raw_samples=self.n_candidates,
                options={"batch_limit": 5, "maxiter": 100},
            )
        return candidates

    def _optimize_botorch_mixed(
        self,
        botorch_acqf: object,
        botorch_bounds: torch.Tensor,
        fixed_features_list: list[dict[int, float]] | None,
        batch_size: int = 1,
    ) -> torch.Tensor:
        """Optimize using BoTorch's optimize_acqf_mixed for mixed categorical spaces."""
        if botorch_acqf is None or botorch_bounds is None or fixed_features_list is None:
            raise ValueError(
                "botorch_mixed sampler requires botorch_acqf, botorch_bounds, and fixed_features_list."
            )

        from botorch.optim.optimize import optimize_acqf_mixed

        candidates, _ = optimize_acqf_mixed(
            acq_function=botorch_acqf,
            bounds=botorch_bounds,
            q=batch_size,
            num_restarts=min(10, max(1, len(fixed_features_list))),
            fixed_features_list=fixed_features_list,
            raw_samples=self.n_candidates,
            options={"batch_limit": 5, "maxiter": 100},
        )
        return candidates
