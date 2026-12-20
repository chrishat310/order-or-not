"""SMAC3 v2 wrapper for mixed-variable single-objective BO.

Requires: pip install smac>=2.0.0 ConfigSpace>=1.0.0

SMAC3 v2's ``HyperparameterOptimizationFacade`` requires a target
function at construction time. We only use ``ask()``/``tell()`` to stay
in control of evaluation timing, so the target function is a dummy
that is never called.
"""

from __future__ import annotations

import logging
import math
import time

import numpy as np
import torch
from torch import Tensor

from mvbo.bo_loop import BOResult
from mvbo.utils.calibration import (
    all_nan_diagnostics,
    gaussian_calibration_diagnostics,
)
from mvbo.utils.logging import log_final, log_init, log_iteration

from .base import BaseBaseline
from ._shared_init import row_to_params, shared_init_X

_logger = logging.getLogger(__name__)


def _smac_calibration_at(facade, config, y: float) -> dict[str, float]:
    """Diagnostic suite at the proposed point for SMAC's RF surrogate.

    SMAC3 v2's facade exposes the surrogate via
    ``facade.intensifier.config_selector._model`` after a few tells. The
    surrogate's ``predict_marginalized(X)`` returns ``(mean, var)`` on the
    ConfigSpace-encoded array. Robust against version drift: any attribute
    miss returns all-nan rather than crashing the BO run.
    """
    try:
        from smac.utils.configspace import convert_configurations_to_array  # type: ignore[import-not-found]
    except Exception:
        return all_nan_diagnostics()

    # Best-effort access — SMAC3 v2's attribute path changes across patches.
    model = None
    candidates = (
        ("intensifier", "config_selector", "_model"),
        ("intensifier", "config_selector", "model"),
        ("optimizer", "config_selector", "_model"),
        ("optimizer", "config_selector", "model"),
    )
    for path in candidates:
        obj = facade
        ok = True
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                ok = False
                break
        if ok:
            model = obj
            break
    if model is None:
        return all_nan_diagnostics()

    try:
        X = convert_configurations_to_array([config])
        # SMAC's RF treats minimisation natively, no sign flip needed.
        if hasattr(model, "predict_marginalized"):
            mu_arr, var_arr = model.predict_marginalized(X)
        elif hasattr(model, "predict"):
            mu_arr, var_arr = model.predict(X)
        else:
            return all_nan_diagnostics()
        mu = float(np.asarray(mu_arr).squeeze())
        var = float(np.asarray(var_arr).squeeze())
        sigma = math.sqrt(max(var, 1e-12))
        return gaussian_calibration_diagnostics(mu, sigma, y)
    except Exception as exc:  # noqa: BLE001
        _logger.debug("SMAC calibration diagnostics failed: %s", exc)
        return all_nan_diagnostics()


def _x_proposed_extra(x: Tensor) -> dict[str, float]:
    """Flatten a (d,) tensor into per-dim x_proposed scalars for W&B logging."""
    x_flat = x.flatten().tolist()
    return {f"x_proposed/dim{j}": float(v) for j, v in enumerate(x_flat)}


class SMACBaseline(BaseBaseline):
    # SMAC's HyperparameterOptimizationFacade uses a Random Forest surrogate.
    surrogate_label = "rf"

    @property
    def name(self) -> str:
        return "smac"

    def _build_configspace(self):
        import ConfigSpace as CS  # type: ignore[import-not-found]
        import ConfigSpace.hyperparameters as CSH  # type: ignore[import-not-found]

        cs = CS.ConfigurationSpace(seed=self.seed)
        for var in self.search_space.variables:
            if var.var_type == "continuous":
                lo, hi = var.bounds
                cs.add(
                    CSH.UniformFloatHyperparameter(
                        var.name, lower=float(lo), upper=float(hi)
                    )
                )
            elif var.var_type == "integer":
                lo, hi = var.bounds
                cs.add(
                    CSH.UniformIntegerHyperparameter(
                        var.name, lower=int(lo), upper=int(hi)
                    )
                )
            elif var.var_type == "categorical":
                n_cats = len(var.categories)
                cs.add(
                    CSH.CategoricalHyperparameter(
                        var.name, choices=[str(i) for i in range(n_cats)]
                    )
                )
        return cs

    def _config_to_tensor(self, config) -> Tensor:
        vals: list[float] = []
        for var in self.search_space.variables:
            v = config[var.name]
            if var.var_type == "categorical":
                vals.append(float(int(v)))
            else:
                vals.append(float(v))
        return torch.tensor(vals, dtype=torch.float64)

    def run(self) -> BOResult:
        from ConfigSpace import Configuration  # type: ignore[import-not-found]
        from smac import HyperparameterOptimizationFacade, Scenario  # type: ignore[import-not-found]
        from smac.runhistory import TrialInfo, TrialValue  # type: ignore[import-not-found]

        cs = self._build_configspace()
        total = self.n_init + self.n_iterations
        scenario = Scenario(
            configspace=cs,
            # Init is warm-started via manual tell() (not ask()), so leave headroom
            # above `total` to avoid SMAC stopping ask() early on budget.
            n_trials=total + self.n_init,
            seed=self.seed,
            deterministic=True,
        )

        # SMAC's facade internally calls logging.basicConfig and replaces the
        # root logger's handlers, which silences any previously-configured
        # loggers (including Hydra's). Snapshot and restore so the caller's
        # logging keeps working after this baseline returns.
        root_logger = logging.getLogger()
        prev_handlers = list(root_logger.handlers)
        prev_level = root_logger.level
        try:
            facade = HyperparameterOptimizationFacade(
                scenario,
                target_function=lambda cfg, seed=0: 0.0,  # never invoked; we ask/tell manually
                overwrite=True,
                logging_level=logging.WARNING,
            )
        finally:
            root_logger.handlers = prev_handlers
            root_logger.setLevel(prev_level)

        t_start = time.perf_counter()
        X_rows: list[Tensor] = []
        y_vals: list[float] = []

        # Shared initial design: warm-start SMAC by telling the SAME Sobol points
        # the in-repo bo_loop uses (built as Configurations and told directly),
        # instead of SMAC's own initial design via ask(). See ._shared_init.
        X_init = shared_init_X(self.search_space, self.n_init, self.seed)
        for i in range(self.n_init):
            x = X_init[i]
            config = Configuration(
                cs, values=row_to_params(self.search_space, x, categorical="str")
            )
            info = TrialInfo(config=config, seed=self.seed)
            y = float(self.objective_fn(x))
            facade.tell(info, TrialValue(cost=y))
            X_rows.append(x)
            y_vals.append(y)

        log_init(self.wandb_run, list(y_vals), elapsed_s=time.perf_counter() - t_start)
        y_best = min(y_vals)

        for i in range(self.n_iterations):
            # elapsed_s is logged cumulatively (from t_start) — it is a W&B step
            # metric, so it must be monotonic, matching the native bo_loop.
            info = facade.ask()
            x = self._config_to_tensor(info.config)
            y = float(self.objective_fn(x))

            # Calibration diagnostic suite at the proposed point. Model is
            # fit on tells 0..i-1; computing PIT BEFORE the next tell mirrors
            # the next-step predictive convention used elsewhere.
            calib_diags = _smac_calibration_at(facade, info.config, y)

            facade.tell(info, TrialValue(cost=y))

            X_rows.append(x)
            y_vals.append(y)
            y_best = min(y_best, y)

            extra = _x_proposed_extra(x)
            for key, val in calib_diags.items():
                extra[f"diagnostics/{key}_at_proposed"] = val

            log_iteration(
                run=self.wandb_run,
                iteration=i + 1,
                y_next=y,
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
