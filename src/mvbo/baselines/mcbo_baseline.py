"""MCBO library wrappers — Casmopolitan, BODi, and GP(Mat 5/2 + HED) + GA + TR.

The three baselines share one wrapper around Huawei's MCBO library
(https://github.com/huawei-noah/HEBO/tree/master/MCBO). Each subclass
configures a `BoBuilder` with a different combination of surrogate /
acquisition optimizer / trust-region primitives, reproducing the top
mixed-variable BO algorithms benchmarked in Dreczkowski et al. (2023).

Install (the upstream repo is a sub-tree of HEBO and is not on PyPI):

    git clone https://github.com/huawei-noah/HEBO.git /tmp/HEBO
    pip install -e /tmp/HEBO/MCBO

After install, ``import mcbo`` should succeed.
"""

from __future__ import annotations

import os
import time
import warnings
from typing import ClassVar

import numpy as np
import torch
from torch import Tensor

from mvbo.bo_loop import BOResult
from mvbo.utils.logging import log_final, log_init, log_iteration

from .base import BaseBaseline
from ._shared_init import row_to_params, shared_init_X


def _install_gpytorch_compat_shim() -> None:
    """Bridge MCBO's gpytorch < 1.10 API onto the modern gpytorch + linear_operator stack.

    MCBO calls ``gpytorch.lazify`` / ``gpytorch.delazify`` at import time
    (``mcbo/models/gp/kernels.py``). Both were removed when gpytorch split
    LazyTensor out into the standalone ``linear_operator`` package. We install
    aliases so the rest of the MCBO codebase keeps working unchanged.

    Idempotent — safe to call from every wrapper instance.
    """
    import gpytorch  # type: ignore[import-untyped]

    if not hasattr(gpytorch, "lazify"):
        try:
            from linear_operator.operators import to_linear_operator  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - install-time issue
            raise ImportError(
                "MCBO compat shim needs `linear_operator` (transitive dep of "
                "gpytorch>=1.10). Install with `pip install linear_operator`."
            ) from exc
        gpytorch.lazify = to_linear_operator  # type: ignore[attr-defined]

    if not hasattr(gpytorch, "delazify"):
        def _delazify(obj):
            if hasattr(obj, "to_dense"):
                return obj.to_dense()
            if hasattr(obj, "evaluate"):
                return obj.evaluate()
            return obj
        gpytorch.delazify = _delazify  # type: ignore[attr-defined]


def _x_proposed_extra(x) -> dict[str, float]:
    """Flatten a (d,) tensor into per-dim x_proposed scalars for W&B logging.

    WHY THIS EXISTS. Without these columns a run cannot be feasibility-corrected:
    `scripts/recompute_feasible_ybest.py` re-evaluates the RAW objective at each proposed
    point to find which proposals were actually feasible, and it reads those points from
    `x_proposed/dim*`. `log_iteration` only emits them when they arrive via `extra=`.

    Every MCBO arm (`casmo_gp`, `bodi_gp`, `gp_hed`, `tabpfn_ga_tr`, `tabpfn_casmo_tr`)
    ran WITHOUT this from the start, so on constrained cells their y_best stayed penalized
    while `gp`/`tabpfn`/`turbo_*`/`hebo_*` were corrected -- not comparable. The corpus
    fingerprint is unmistakable: on 2026-08-23, `bodi_gp`, `gp_hed` and `casmo_gp` had ZERO
    corrected rows on cantilever_section, pressure_vessel_headtype and spring_material,
    and non-zero ONLY on `welded_beam_categorical` -- the one cell whose MCBO runs were
    re-run under a one-off instrumentation fix that was applied to
    the RUNS but never to this file. The defect regenerated on the next launch (NL-7).

    Copied verbatim from `turbo_baseline._x_proposed_extra` / `hebo_baseline._x_proposed_extra`
    so all arms emit an identical schema.
    """
    x_flat = x.flatten().tolist()
    return {f"x_proposed/dim{j}": float(v) for j, v in enumerate(x_flat)}


class _MCBOBaseline(BaseBaseline):
    """Shared logic for MCBO BoBuilder-based baselines.

    Subclasses set the four primitive IDs as class attributes.
    """

    # Subclasses must set these.
    model_id: ClassVar[str] = ""
    acq_opt_id: ClassVar[str] = ""
    acq_func_id: ClassVar[str] = "ei"
    tr_id: ClassVar[str | None] = "basic"
    init_sampling_strategy: ClassVar[str] = "sobol_scramble"
    # Device the MCBO optimiser/model are built on. "cpu" for all GP-family
    # arms (the MCBO GP path is CPU-only here); TabPFN-MCBO arms override to
    # "cuda" to run FM inference on the GPU. Env MVBO_MCBO_DEVICE overrides;
    # falls back to cpu (with a warning) if cuda is unavailable.
    mcbo_device: ClassVar[str] = "cpu"

    def _resolve_device(self) -> str:
        dev = os.environ.get("MVBO_MCBO_DEVICE", self.mcbo_device)
        if dev == "cuda" and not torch.cuda.is_available():
            warnings.warn(
                f"{type(self).__name__}: mcbo_device='cuda' but CUDA is "
                "unavailable — falling back to cpu (TabPFN inference will be slow).",
                stacklevel=2,
            )
            dev = "cpu"
        return dev

    def _build_search_space(self):
        _install_gpytorch_compat_shim()
        from mcbo.search_space import SearchSpace  # type: ignore[import-not-found]

        params: list[dict] = []
        for var in self.search_space.variables:
            if var.var_type == "continuous":
                lo, hi = var.bounds
                params.append({"name": var.name, "type": "num", "lb": float(lo), "ub": float(hi)})
            elif var.var_type == "integer":
                lo, hi = var.bounds
                params.append({"name": var.name, "type": "int", "lb": int(lo), "ub": int(hi)})
            elif var.var_type == "categorical":
                n_cats = len(var.categories)
                # Use integer-valued category labels (not strings). MCBO's
                # method_suggest builds x_next as a `dtype=float` DataFrame and
                # then copies x_init into it; pandas>=2 raises LossySetitemError
                # if the source column is str-typed. Integer labels live happily
                # inside a float64 column so the broken path is sidestepped.
                params.append(
                    {
                        "name": var.name,
                        "type": "nominal",
                        "categories": list(range(n_cats)),
                    }
                )
            else:
                raise ValueError(f"Unsupported var_type: {var.var_type}")
        return SearchSpace(params=params)

    def _row_to_tensor(self, row) -> Tensor:
        vals: list[float] = []
        for var in self.search_space.variables:
            v = row[var.name].iloc[0]
            if var.var_type == "categorical":
                vals.append(float(int(v)))
            else:
                vals.append(float(v))
        return torch.tensor(vals, dtype=torch.float64)

    def run(self) -> BOResult:
        _install_gpytorch_compat_shim()
        from mcbo.optimizers.bo_builder import BoBuilder  # type: ignore[import-not-found]

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        mcbo_search_space = self._build_search_space()

        bo_builder = BoBuilder(
            model_id=self.model_id,
            acq_opt_id=self.acq_opt_id,
            acq_func_id=self.acq_func_id,
            tr_id=self.tr_id,
            init_sampling_strategy=self.init_sampling_strategy,
        )
        opt = bo_builder.build_bo(
            search_space=mcbo_search_space,
            n_init=self.n_init,
            device=torch.device(self._resolve_device()),
        )

        t_start = time.perf_counter()
        X_rows: list[Tensor] = []
        y_vals: list[float] = []

        # Shared initial design: evaluate the SAME Sobol points the in-repo
        # bo_loop uses and warm-start MCBO's buffer, instead of letting MCBO
        # self-sample its own (different, worse) init. We keep MCBO's own
        # suggest() DataFrame skeleton (guaranteed correct schema/dtype) and
        # only overwrite its values with the shared point — observe() then
        # records the shared (x, y). See ._shared_init.
        X_init = shared_init_X(self.search_space, self.n_init, self.seed)
        for i in range(self.n_init):
            x = X_init[i]
            x_df = opt.suggest(1)
            for name, val in row_to_params(self.search_space, x, categorical="int").items():
                x_df[name] = float(val)
            y = float(self.objective_fn(x))
            opt.observe(x_df, np.array([[y]], dtype=float))
            X_rows.append(x)
            y_vals.append(y)

        log_init(self.wandb_run, list(y_vals), elapsed_s=time.perf_counter() - t_start)
        y_best = min(y_vals)

        for i in range(self.n_iterations):
            # elapsed_s is logged cumulatively (from t_start) — it is a W&B step
            # metric, so it must be monotonic, matching the native bo_loop.
            x_df = opt.suggest(1)
            x = self._row_to_tensor(x_df)
            y = float(self.objective_fn(x))
            opt.observe(x_df, np.array([[y]], dtype=float))

            X_rows.append(x)
            y_vals.append(y)
            y_best = min(y_best, y)

            log_iteration(
                run=self.wandb_run,
                iteration=i + 1,
                y_next=y,
                y_best=y_best,
                n_evals=self.n_init + i + 1,
                elapsed_s=time.perf_counter() - t_start,
                optimal_value=self.optimal_value,
                extra=_x_proposed_extra(x),
            )

        X_all = torch.stack(X_rows, dim=0)
        y_all = torch.tensor(y_vals, dtype=torch.float64)
        result = self._make_result(X_all, y_all)
        log_final(self.wandb_run, result, optimal_value=self.optimal_value)
        return result


class CasmopolitanBaseline(_MCBOBaseline):
    """Casmopolitan (Wan et al., 2021): GP (Mat 5/2 + Overlap) + IS (HC+GD) + TR."""

    surrogate_label = "casmo_gp"
    model_id = "gp_o"
    acq_opt_id = "is"
    acq_func_id = "ei"
    tr_id = "basic"

    @property
    def name(self) -> str:
        return "casmopolitan"


class BODiBaseline(_MCBOBaseline):
    """BODi (Deshwal et al., 2023): GP with dictionary-based HED kernel + IS + TR."""

    surrogate_label = "bodi_gp"
    model_id = "gp_hed"
    acq_opt_id = "is"
    acq_func_id = "ei"
    tr_id = "basic"

    @property
    def name(self) -> str:
        return "bodi"


class GPHedGANoTRBaseline(_MCBOBaseline):
    """GP (Mat 5/2 + HED) + GA, TRUST REGION REMOVED. The GP half of NL-4.

    WHY THIS ARM EXISTS. `mat52_hed_ga_tr` and `tabpfn_ga_tr` were both described as a
    "global GA" until a 2026-08-22 code check showed otherwise: `bo_base.py:267` passes
    `tr_manager` into the acquisition optimizer, and `genetic_algorithm_acq_optimizer.py`
    seeds its start point from `tr_manager.center` (:101) and samples with
    `x_centre=tr_manager.center` (:91, :134, :248). With `tr_id="basic"` the population is
    TR-CONFINED. So every GA measurement in the corpus is a CONFINED-population point, and
    the genuinely global case -- the one `08_discussion`'s support account actually turns
    on -- has never been run.

    Setting `tr_id = None` takes those branches instead: no centre, no radius, the GA
    searches the whole space and its population is free to concentrate wherever it likes.
    That is the single deviation from `mat52_hed_ga_tr`; everything else is inherited.

    WHAT IT DISCRIMINATES. Paired with `TabPFNGANoTRBaseline` it gives a double difference
    against the confined result (`tabpfn_ga_tr - tabpfn` = -0.159, P=0.002, 8-cell ordinal
    tier). If unconfined hurts the frozen model MORE than confined, confinement is doing
    real work and the support account survives. If it hurts the SAME, persistent-population
    dynamics own the whole effect and the account needs restating. Both outcomes are
    informative; only not running it is not.

    COST IS UNMEASURED ON THIS PATH. Without a TR the search region never shrinks, so the
    per-iteration cost cannot be extrapolated from `tabpfn_ga_tr`'s 2.6 s/iter. Gate one
    seed and measure before sizing an array.
    """

    surrogate_label = "gp_hed_notr"
    model_id = "gp_hed"
    acq_opt_id = "ga"
    acq_func_id = "ei"
    tr_id = None

    @property
    def name(self) -> str:
        return "mat52_hed_ga_notr"


class GPHedGATRBaseline(_MCBOBaseline):
    """GP (Mat 5/2 + HED) + GA + TR — the new mixed-variable SOTA from Appendix D.2.

    Statistically significant lower rank than known mixed-variable BO algorithms
    and non-BO baselines across the four mixed-variable tasks in the paper.
    """

    surrogate_label = "gp_hed"
    model_id = "gp_hed"
    acq_opt_id = "ga"
    acq_func_id = "ei"
    tr_id = "basic"

    @property
    def name(self) -> str:
        return "mat52_hed_ga_tr"
