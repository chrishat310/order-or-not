"""HEBO wrapper for mixed-variable single-objective BO.

Requires: pip install HEBO>=0.3.5

Categoricals are encoded as HEBO integer params over ``[0, n_cats-1]``.
HEBO's GP treats integer inputs as numerical features — this is fine for
index semantics, but note it is not a native categorical kernel.
"""

from __future__ import annotations

import logging
import math
import time

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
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
_HEBO_CALIB_WARNED = False  # warn once per process on first failure (visibility)
_HEBO_CALIB_ENTERED = False  # info-log once per process on first call (confirms hook is reached)
_HEBO_CALIB_MODEL_READY = False  # info-log once per process when model first becomes available


# HEBO 0.3.6 builds its surrogate as a LOCAL inside ``HEBO.suggest`` and never
# assigns ``self.model``. The calibration hook below therefore found ``None`` on
# every call and returned all-nan silently -- it bails at the None check BEFORE the
# warn path, so nothing surfaced in the logs. Verified against the corpus: hebo_gp
# runs carry 200 iterations of pit_at_proposed with zero non-nan values.
#
# There is no seam on the optimizer to recover it, so record the model where it is
# constructed. This is diagnostic-only: it touches no suggest/observe state and
# cannot change which points the arm proposes.
_LAST_MODEL: list = [None]


def _install_model_recorder() -> None:
    """Record HEBO's per-iteration surrogate so calibration can read it.

    Idempotent in the patching, but ALWAYS clears the recorded model. If two arms
    run in one process, a stale model from the previous arm would otherwise be read
    during the next arm's rand_sample init phase -- yielding plausible calibration
    numbers attributed to the wrong surrogate.
    """
    import hebo.optimizers.hebo as _hebo_mod  # type: ignore[import-not-found]

    _LAST_MODEL[0] = None
    if getattr(_hebo_mod.get_model, "_mvbo_recording", False):
        return
    _orig_get_model = _hebo_mod.get_model

    def _recording_get_model(*args, **kwargs):
        model = _orig_get_model(*args, **kwargs)
        _LAST_MODEL[0] = model
        return model

    _recording_get_model._mvbo_recording = True  # type: ignore[attr-defined]
    _hebo_mod.get_model = _recording_get_model
    _logger.info("HEBO model recorder installed (calibration diagnostics enabled)")


def _hebo_calibration_at(opt, rec: pd.DataFrame, y: float) -> dict[str, float]:
    """Diagnostic suite at the proposed point for a HEBO optimizer.

    HEBO's internal model is exposed via ``opt.model`` after the rand_sample
    init phase, and HEBO's design space via ``opt.space``. The model's
    ``predict()`` expects pre-encoded ``(Xc, Xe)`` tensors (continuous +
    enumerable features), NOT a raw pandas DataFrame --- pass the DataFrame
    through ``space.transform(rec)`` first. Returns all-nan when the model
    or space is not yet available (e.g. mid-init).

    First-failure-per-process is logged at WARNING so the slurm output
    surfaces the problem; subsequent failures degrade silently to DEBUG to
    avoid flooding the log.
    """
    global _HEBO_CALIB_WARNED, _HEBO_CALIB_ENTERED, _HEBO_CALIB_MODEL_READY
    if not _HEBO_CALIB_ENTERED:
        _logger.info("HEBO calibration hook: first call (subsequent calls silent at INFO)")
        _HEBO_CALIB_ENTERED = True
    # `opt.model` first in case a future HEBO exposes it; fall back to the recorder.
    model = getattr(opt, "model", None) or _LAST_MODEL[0]
    space = getattr(opt, "space", None)
    if model is None or space is None:
        return all_nan_diagnostics()
    if not _HEBO_CALIB_MODEL_READY:
        _logger.info(
            "HEBO calibration hook: model+space now available (model=%s, space=%s)",
            type(model).__name__, type(space).__name__,
        )
        _HEBO_CALIB_MODEL_READY = True
    try:
        Xc, Xe = space.transform(rec)
        result = model.predict(Xc, Xe)
        if not (isinstance(result, tuple) and len(result) == 2):
            raise TypeError(f"model.predict returned {type(result).__name__}, expected (mu, var) tuple")
        mu_arr, var_arr = result
        # HEBO models can return torch tensors (with grad) or numpy arrays.
        if hasattr(mu_arr, "detach"):
            mu_arr = mu_arr.detach().cpu().numpy()
        if hasattr(var_arr, "detach"):
            var_arr = var_arr.detach().cpu().numpy()
        mu_flat = np.asarray(mu_arr).reshape(-1)
        var_flat = np.asarray(var_arr).reshape(-1)
        if mu_flat.size == 0 or var_flat.size == 0:
            raise ValueError("predict returned empty mu/var")
        mu = float(mu_flat[0])
        var = float(var_flat[0])
        if not (math.isfinite(mu) and math.isfinite(var)):
            raise ValueError(f"predict returned non-finite mu={mu}, var={var}")
        if var <= 0:
            raise ValueError(f"predict returned non-positive var={var} (mu={mu})")
        sigma = math.sqrt(var)
        return gaussian_calibration_diagnostics(mu, sigma, y)
    except Exception as exc:  # noqa: BLE001 --- degrade gracefully
        if not _HEBO_CALIB_WARNED:
            _logger.warning("HEBO calibration diagnostics failed (first occurrence; "
                            "subsequent failures silent): %s: %s",
                            type(exc).__name__, exc)
            _HEBO_CALIB_WARNED = True
        else:
            _logger.debug("HEBO calibration diagnostics failed: %s", exc)
        return all_nan_diagnostics()


def _x_proposed_extra(x: Tensor) -> dict[str, float]:
    """Flatten a (d,) tensor into per-dim x_proposed scalars for W&B logging."""
    x_flat = x.flatten().tolist()
    return {f"x_proposed/dim{j}": float(v) for j, v in enumerate(x_flat)}


class HEBOBaseline(BaseBaseline):
    # HEBO defaults to a GP, but encodes categoricals as integer features rather
    # than a native categorical kernel — distinguish from the in-repo GP.
    surrogate_label = "hebo_gp"

    # Surrogate selection is a class-level hook so a subclass can swap the model
    # WITHOUT touching the run loop below. That is what keeps `hebo_gp` vs a
    # swapped-surrogate arm a genuine single-factor contrast: MACE, the NSGA-II
    # inner optimizer, the target warping and the shared init are all inherited
    # verbatim rather than reimplemented. See hebo_tabpfn_baseline.
    hebo_model_name = "gp"

    @property
    def name(self) -> str:
        return "hebo"

    def _hebo_model_config(self, space) -> dict | None:
        """Extra config forwarded to HEBO's model factory. None = HEBO's own default."""
        return None

    def _build_design_space(self) -> list[dict]:
        params: list[dict] = []
        for var in self.search_space.variables:
            if var.var_type == "continuous":
                lo, hi = var.bounds
                params.append(
                    {"name": var.name, "type": "num", "lb": float(lo), "ub": float(hi)}
                )
            elif var.var_type == "integer":
                lo, hi = var.bounds
                params.append(
                    {"name": var.name, "type": "int", "lb": int(lo), "ub": int(hi)}
                )
            elif var.var_type == "categorical":
                n_cats = len(var.categories)
                params.append(
                    {"name": var.name, "type": "int", "lb": 0, "ub": n_cats - 1}
                )
        return params

    def _row_to_tensor(self, rec: pd.DataFrame) -> Tensor:
        vals = [float(rec[var.name].iloc[0]) for var in self.search_space.variables]
        return torch.tensor(vals, dtype=torch.float64)

    def run(self) -> BOResult:
        from hebo.design_space.design_space import DesignSpace  # type: ignore[import-not-found]
        from hebo.optimizers.hebo import HEBO  # type: ignore[import-not-found]

        _install_model_recorder()

        np.random.seed(self.seed)

        space = DesignSpace().parse(self._build_design_space())
        opt = HEBO(
            space,
            model_name=self.hebo_model_name,
            rand_sample=self.n_init,
            model_config=self._hebo_model_config(space),
        )

        t_start = time.perf_counter()

        # Shared initial design: warm-start HEBO from the SAME Sobol points the
        # in-repo bo_loop uses, instead of HEBO's own rand_sample init. See
        # ._shared_init.
        X_init = shared_init_X(self.search_space, self.n_init, self.seed)
        X_rows: list[Tensor] = []
        y_vals: list[float] = []
        init_rows: list[dict] = []
        for i in range(self.n_init):
            x = X_init[i]
            init_rows.append(row_to_params(self.search_space, x, categorical="int"))
            y = float(self.objective_fn(x))
            X_rows.append(x)
            y_vals.append(y)
        init_recs = pd.DataFrame(init_rows)
        opt.observe(init_recs, np.array(y_vals).reshape(-1, 1))

        log_init(self.wandb_run, list(y_vals), elapsed_s=time.perf_counter() - t_start)
        y_best = min(y_vals)

        for i in range(self.n_iterations):
            # elapsed_s is logged cumulatively (from t_start) — it is a W&B step
            # metric, so it must be monotonic, matching the native bo_loop.
            rec = opt.suggest(n_suggestions=1)
            x = self._row_to_tensor(rec)
            y = float(self.objective_fn(x))

            # Calibration diagnostic suite at the proposed point. Model state
            # here is fit on iterations 0..i-1 (BEFORE the new (x_i, y_i) is
            # told to opt.observe), so F̂_x(y) is the genuine next-step PIT.
            calib_diags = _hebo_calibration_at(opt, rec, y)

            opt.observe(rec, np.array([[y]]))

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
