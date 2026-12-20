"""Gradient-free variant of MCBO's InterleavedSearchAcqOptimizer, batched across restarts.

``InterleavedSearchAcqOptimizer._optimize`` (mcbo/acq_optimizers/interleaved_search_acq_optimizer.py)
optimises its numeric block by Adam gradient steps through the surrogate. Our frozen-TabPFN
wrapper's ``predict()`` detaches its outputs (``support_grad = False``), so ``acq_x.backward()``
raises ``RuntimeError`` on every call; the parent code catches this with a bare
``except RuntimeError: print(...)`` and silently never moves ``x_numeric``, while still paying
one forward acquisition pass per inner iteration for a no-op step.

This module fixes that with a zeroth-order analogue of the parent's step (same step geometry
and magnitude, random sign instead of the gradient's sign, accepted on improvement) and, since
the ``n_restarts`` chains are independent, batches their acquisition calls into one call per
sub-step instead of the parent's sequential per-chain loop. TabPFN's forward latency is
dominated by the fitted context and is nearly flat in query-batch size, so this changes zero
acquisition evaluations, only how many calls carry them.
"""

from __future__ import annotations

import numpy as np
import torch

from mvbo.baselines.mcbo_baseline import _install_gpytorch_compat_shim

_GRADFREE_IS_CLASS = None


def make_gradfree_is_class():
    """Lazy-construct (and cache) the GradFreeInterleavedSearchAcqOptimizer class.

    Installs the gpytorch compat shim before importing mcbo, mirroring the
    ``_make_tabpfn_mcbo_model_class`` idiom in tabpfn_mcbo_baseline.py. The class object is
    cached at module scope so repeated calls return the same class (important for isinstance
    checks and for not re-registering the class on every BO iteration).
    """
    global _GRADFREE_IS_CLASS
    if _GRADFREE_IS_CLASS is not None:
        return _GRADFREE_IS_CLASS

    _install_gpytorch_compat_shim()

    from mcbo.acq_optimizers.interleaved_search_acq_optimizer import InterleavedSearchAcqOptimizer
    from mcbo.utils.discrete_vars_utils import round_discrete_vars
    from mcbo.utils.distance_metrics import hamming_distance
    from mcbo.trust_region.tr_utils import sample_numeric_and_nominal_within_tr

    class GradFreeInterleavedSearchAcqOptimizer(InterleavedSearchAcqOptimizer):
        """InterleavedSearchAcqOptimizer with a gradient-free numeric sub-step, restarts batched.

        Overrides ONLY ``_optimize`` (and ``__init__``/``name`` to report the maximiser
        configuration). ``optimize``, ``_reconstruct_x`` and ``_mutate_nominal`` are inherited
        unchanged from the parent.
        """

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # seed (n_restarts) + per-inner-iteration numeric & nominal batched calls
            # (2 * n_iter, each costing n_restarts evaluations in the all-active case) +
            # final re-evaluation (n_restarts) -- see mcbo_gradfree_is.py module docstring.
            self.acq_evals_per_bo_iter = self.n_restarts * (1 + 2 * self.n_iter + 1)
            num_lr = getattr(self, "num_lr", None)
            print(
                f"MCBO interleaved search (gradient-free numeric sub-step): "
                f"n_restarts={self.n_restarts}, n_iter={self.n_iter}, num_lr={num_lr}, "
                f"nominal_tol={self.nominal_tol}; numeric block = random-sign step of "
                f"magnitude num_lr accepted on improvement (the frozen surrogate declares "
                f"support_grad=False, so the parent's Adam/backward path is a no-op); "
                f"acquisition evaluations per BO iteration = {self.acq_evals_per_bo_iter}; "
                f"restart chains evaluated {self.n_restarts}-per-acquisition-call",
                flush=True,
            )

        @property
        def name(self) -> str:
            return "IS-gradfree"

        def _batched_acq(self, acq_func, model, acq_evaluate_kwargs, device, dtype, rows):
            """Stack candidate rows into one (n, num_dims) tensor and evaluate once."""
            X = torch.stack(rows, dim=0)
            with torch.no_grad():
                return acq_func(X.to(device, dtype), model, **acq_evaluate_kwargs)

        def _optimize(self,
                      x: torch.Tensor,
                      n_suggestions: int,
                      x_observed: torch.Tensor,
                      model,
                      acq_func,
                      acq_evaluate_kwargs: dict,
                      tr_manager,
                      ) -> torch.Tensor:

            if n_suggestions > 1:
                import warnings
                warnings.warn('Interleaved search acquisition optimizer was not extended to batched setting')

            dtype, device = model.dtype, model.device

            # --- Sample initialisation (verbatim from the parent) ---
            x_centre = x.clone()
            x0, numeric_lb, numeric_ub = sample_numeric_and_nominal_within_tr(
                x_centre=x_centre,
                search_space=self.search_space,
                tr_manager=tr_manager,
                n_points=self.n_restarts,
                numeric_dims=self.numeric_dims,
                discrete_choices=self.discrete_choices,
                max_n_perturb_num=self.max_n_perturb_num,
                model=model,
                return_numeric_bounds=True
            )

            if not np.all(self.input_eval_from_transfx(transf_x=x0)):
                point_sampler = lambda n_points: self.search_space.inverse_transform(
                    sample_numeric_and_nominal_within_tr(
                        x_centre=x_centre,
                        search_space=self.search_space,
                        tr_manager=tr_manager,
                        n_points=n_points,
                        numeric_dims=self.numeric_dims,
                        discrete_choices=self.discrete_choices,
                        max_n_perturb_num=self.max_n_perturb_num,
                        model=model,
                        return_numeric_bounds=False
                    )
                )
                x0 = self.search_space.transform(
                    self.sample_input_valid_points(n_points=self.n_restarts, point_sampler=point_sampler)
                )

            # --- Per-chain state, carried simultaneously instead of the parent's sequential loop ---
            n_chains = x0.shape[0]
            x_numeric_chains = [x_[self.numeric_dims].clone() for x_ in x0]
            x_nominal_chains = [x_[self.search_space.nominal_dims].clone() for x_ in x0]
            active = [True] * n_chains

            # Seed every chain's current acquisition value with ONE batched call.
            seed_rows = [
                self._reconstruct_x(x_numeric_chains[i], x_nominal_chains[i])
                for i in range(n_chains)
            ]
            acq_x_chains = self._batched_acq(
                acq_func, model, acq_evaluate_kwargs, device, dtype, seed_rows
            ).tolist()

            for _ in range(self.n_iter):
                active_idx = [i for i in range(n_chains) if active[i]]
                if not active_idx:
                    break

                if self.search_space.num_numeric > 0:
                    # Gradient-free numeric sub-step: random-sign coordinate step of the same
                    # per-dimension magnitude as the parent's Adam step (its own comment: "magnitude
                    # of grad descent update in each dimension == learning rate"). Never calls
                    # .backward(), never sets requires_grad, never computes a finite-difference
                    # gradient -- everything here runs under torch.no_grad().
                    proposals = {}
                    with torch.no_grad():
                        for i in active_idx:
                            x_numeric = x_numeric_chains[i]
                            x_nominal = x_nominal_chains[i]
                            sign = torch.randint(0, 2, x_numeric.shape, device=x_numeric.device) * 2 - 1
                            step = sign.to(dtype=x_numeric.dtype) * self.num_lr
                            cand_numeric = x_numeric + step
                            cand_numeric = round_discrete_vars(
                                x=cand_numeric, discrete_dims=self.disc_dims_in_numeric,
                                choices=self.discrete_choices
                            )
                            cand_numeric = torch.clip(cand_numeric, min=numeric_lb, max=numeric_ub)
                            full_cand = self._reconstruct_x(cand_numeric, x_nominal)
                            # NOTE: the parent evaluates its input constraints on the PRE-step
                            # candidate (x_cand_copy, built before round/clip) -- a parent bug.
                            # We check the actual proposal (full_cand) instead. This branch is
                            # inert when input_constraints is None (the case for this campaign's
                            # cells): input_eval_from_transfx then returns all-True.
                            if not np.all(self.input_eval_from_transfx(transf_x=full_cand)):
                                cand_numeric = x_numeric.clone()
                                full_cand = self._reconstruct_x(cand_numeric, x_nominal)
                            proposals[i] = (cand_numeric, full_cand)

                    eval_idx = list(proposals.keys())
                    acq_vals = self._batched_acq(
                        acq_func, model, acq_evaluate_kwargs, device, dtype,
                        [proposals[i][1] for i in eval_idx],
                    )
                    for pos, i in enumerate(eval_idx):
                        val = acq_vals[pos].item()
                        if val < acq_x_chains[i]:
                            x_numeric_chains[i] = proposals[i][0]
                            acq_x_chains[i] = val

                if self.search_space.num_nominal > 0:
                    # Mutation-acceptance search, verbatim per chain (costs no acquisition
                    # evaluations). A chain whose tolerance is exhausted (tol_ < 0) becomes
                    # INACTIVE -- the analogue, in this batched setting, of the parent's `break`
                    # out of its inner per-chain loop.
                    neighbour_candidates = {}
                    for i in active_idx:
                        x_numeric = x_numeric_chains[i]
                        x_nominal = x_nominal_chains[i]

                        is_valid = False
                        tol_ = self.nominal_tol
                        while not is_valid:
                            neighbour_nominal = self._mutate_nominal(x_nominal)
                            if not np.all(self.input_eval_from_transfx(
                                    transf_x=self._reconstruct_x(x_numeric, neighbour_nominal))):
                                continue
                            if 0 <= hamming_distance(x_centre[self.search_space.nominal_dims], neighbour_nominal,
                                                     normalize=False) <= tr_manager.get_nominal_radius():
                                is_valid = True
                            else:
                                tol_ -= 1
                            if tol_ < 0:
                                break
                        if tol_ < 0:
                            active[i] = False
                            continue

                        neighbour_candidates[i] = neighbour_nominal

                    eval_idx = list(neighbour_candidates.keys())
                    if eval_idx:
                        acq_vals = self._batched_acq(
                            acq_func, model, acq_evaluate_kwargs, device, dtype,
                            [
                                self._reconstruct_x(x_numeric_chains[i], neighbour_candidates[i])
                                for i in eval_idx
                            ],
                        )
                        for pos, i in enumerate(eval_idx):
                            val = acq_vals[pos].item()
                            if val < acq_x_chains[i]:
                                x_nominal_chains[i] = neighbour_candidates[i].clone()
                                acq_x_chains[i] = val

            # --- Final re-evaluation, kept for parity with the parent's per-chain re-evaluation ---
            final_rows = [
                self._reconstruct_x(x_numeric_chains[i], x_nominal_chains[i])
                for i in range(n_chains)
            ]
            final_acq = self._batched_acq(
                acq_func, model, acq_evaluate_kwargs, device, dtype, final_rows
            )
            x_list = final_rows
            acq_list = final_acq.tolist()

            # --- Selection logic, copied verbatim from the parent ---
            indices = np.argsort(acq_list)

            valid = False
            for idx in indices:
                x_ = x_list[idx]
                if torch.logical_not((x_.unsqueeze(0) == x_observed).all(axis=1)).all():
                    valid = True
                    break

            if not valid:
                x_ = self.search_space.transform(self.search_space.sample(1))
            else:
                x_ = x_.unsqueeze(0)

            return x_

    _GRADFREE_IS_CLASS = GradFreeInterleavedSearchAcqOptimizer
    return _GRADFREE_IS_CLASS


__all__ = ["make_gradfree_is_class"]
