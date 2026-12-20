"""Optuna TPE wrapper for mixed-variable single-objective BO.

Requires: pip install optuna>=3.5.0
"""

from __future__ import annotations

import time

import torch
from torch import Tensor

from mvbo.bo_loop import BOResult
from mvbo.utils.logging import log_final, log_init, log_iteration

from .base import BaseBaseline
from ._shared_init import row_to_params, shared_init_X


def _x_proposed_extra(x: Tensor) -> dict[str, float]:
    """Flatten a (d,) tensor into per-dim x_proposed scalars for W&B logging.

    WITHOUT THIS, THE ARM IS FEASIBILITY-UNCORRECTABLE AND SILENTLY SO.
    recompute_feasible_ybest.py decodes each proposal from `x_proposed/dim*` to re-evaluate the
    RAW objective at points it can verify feasible. An arm that never logs those columns is
    recorded as `missing_cols` in xpull_errors.csv, its runs are never evaluated, and the patch
    step writes NaN -- which downstream reads as "never found a feasible design".

    That is exactly what happened on 2026-08-25: all 40 tpe runs on the 4 constrained CPC cells
    came back NaN while rf came back 40/40 corrected, and the 100%/0% split was very nearly
    written up as a finding about TPE's independent marginals being unable to represent coupled
    constraints. It was this missing kwarg. Mirrors smac_baseline.py:88-92 exactly.
    """
    x_flat = x.flatten().tolist()
    return {f"x_proposed/dim{j}": float(v) for j, v in enumerate(x_flat)}


class OptunaTPEBaseline(BaseBaseline):
    """Optuna TPESampler via ask/tell. Categoricals are string-cast integer indices."""

    surrogate_label = "tpe"

    @property
    def name(self) -> str:
        return "optuna_tpe"

    def _suggest(self, trial) -> Tensor:
        vals: list[float] = []
        for var in self.search_space.variables:
            if var.var_type == "continuous":
                lo, hi = var.bounds
                vals.append(float(trial.suggest_float(var.name, float(lo), float(hi))))
            elif var.var_type == "integer":
                lo, hi = var.bounds
                vals.append(float(trial.suggest_int(var.name, int(lo), int(hi))))
            elif var.var_type == "categorical":
                n_cats = len(var.categories)
                choice = trial.suggest_categorical(
                    var.name, [str(i) for i in range(n_cats)]
                )
                vals.append(float(int(choice)))
        return torch.tensor(vals, dtype=torch.float64)

    def run(self) -> BOResult:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        # n_startup_trials must match n_init so the random/init phase boundary
        # logged to wandb actually corresponds to TPE's modelled-vs-random split.
        # multivariate=True (with group=True) gives a joint posterior over
        # correlated dimensions; the default univariate TPE models each variable
        # independently and underperforms badly on BO benchmarks.
        sampler = optuna.samplers.TPESampler(
            seed=self.seed,
            n_startup_trials=self.n_init,
            multivariate=True,
            group=True,
        )
        study = optuna.create_study(direction="minimize", sampler=sampler)

        t_start = time.perf_counter()
        X_rows: list[Tensor] = []
        y_vals: list[float] = []
        y_best = float("inf")

        # Shared initial design: enqueue the SAME Sobol points the in-repo
        # bo_loop uses as TPE's startup trials, instead of TPE's own random
        # startup sampling. See ._shared_init.
        X_init = shared_init_X(self.search_space, self.n_init, self.seed)

        for step in range(self.n_init + self.n_iterations):
            # elapsed_s is logged cumulatively (from t_start) — it is a W&B step
            # metric, so it must be monotonic, matching the native bo_loop.
            if step < self.n_init:
                study.enqueue_trial(
                    row_to_params(self.search_space, X_init[step], categorical="str")
                )
            trial = study.ask()
            x = self._suggest(trial)
            y = float(self.objective_fn(x))
            study.tell(trial, y)

            X_rows.append(x)
            y_vals.append(y)
            y_best = min(y_best, y)

            if step == self.n_init - 1:
                log_init(
                    self.wandb_run,
                    list(y_vals),
                    elapsed_s=time.perf_counter() - t_start,
                )
            elif step >= self.n_init:
                iter_idx = step - self.n_init + 1
                log_iteration(
                    run=self.wandb_run,
                    iteration=iter_idx,
                    y_next=y,
                    y_best=y_best,
                    n_evals=step + 1,
                    elapsed_s=time.perf_counter() - t_start,
                    optimal_value=self.optimal_value,
                    extra=_x_proposed_extra(x),
                )

        X_all = torch.stack(X_rows, dim=0)
        y_all = torch.tensor(y_vals, dtype=torch.float64)
        result = self._make_result(X_all, y_all)
        log_final(self.wandb_run, result, optimal_value=self.optimal_value)
        return result
