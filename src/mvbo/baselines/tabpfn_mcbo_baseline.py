"""TabPFN as a surrogate inside MCBO's optimization wrappers.

This adapter lets us swap MCBO's GP surrogate for TabPFN while keeping
MCBO's acquisition optimizer (interleaved search or genetic algorithm)
and trust-region machinery unchanged. The factorial study this enables
isolates "surrogate quality" from "acquisition machinery" by giving
TabPFN the same wrappers as Casmopolitan / BODi / mat52_hed_ga_tr.

## Architecture

Two subclasses:
    TabPFNCasmoTRBaseline   = TabPFN + IS (interleaved search) + TR
    TabPFNGATRBaseline      = TabPFN + GA (genetic algorithm)   + TR

These use a custom ``TabPFNBoBuilder`` that overrides MCBO's
``BoBuilder.get_model()`` to construct a ``TabPFNMcboModel`` when
``model_id == "tabpfn"``. The model itself wraps the existing
``mvbo.surrogates.tabpfn_surrogate.TabPFNSurrogate`` and exposes the
ModelBase API (fit / predict / y_to_fit_y / fit_y_to_y) that MCBO
expects.

## Adapter status

1. RESOLVED — predictions are returned in standardised fit_y space:
   ``fit()`` fits the surrogate on ``self.fit_y`` (the standardised
   targets) and ``predict()`` applies no inverse transform, so mean and
   variance are in the space MCBO's acquisition works in.
   ``TabPFNSurrogate.predict`` returns ``(mean, VARIANCE)``, not a
   standard deviation (src/mvbo/surrogates/tabpfn_surrogate.py, "Return
   (mean, variance) from the predictive distribution"), which is what
   MCBO's EI expects at ``acq_funcs/ei.py``
   (``std = var.clamp_min(1e-9).sqrt()``).

2. RESOLVED — shapes and dtypes: ``predict()`` accepts ``(n, d)``,
   unsqueezes 1-D outputs to ``(n, 1)``, casts non-float32 input down
   for TabPFN and returns predictions on the query device; MCBO's
   ``SingleObjAcqBase.__call__`` views a 1-D ``x`` as ``(1, d)`` before
   calling ``evaluate``.

3. RESOLVED — ``cat_dims`` are threaded as ``list(self.nominal_dims)``,
   which ``ModelBase`` sets from ``search_space.nominal_dims``
   (mcbo/models/model_base.py:49), i.e. MCBO's own nominal columns in
   the transformed space the model is fitted in.

4. RESOLVED by the gradient-free interleaved search in
   ``mcbo_gradfree_is.py``. ``support_grad`` stays False, which is
   truthful. The earlier note that "ga and is should work without
   gradients" was WRONG for "is": MCBO's
   ``InterleavedSearchAcqOptimizer`` unconditionally calls
   ``acq_x.backward()`` and swallows the resulting ``RuntimeError``, so
   the numeric block silently never moved while still paying one
   forward pass per inner iteration. "ga" is unaffected and needs no
   change.

5. RESOLVED — smoke-tested before launch; the cluster gate is the
   record.
"""

from __future__ import annotations

from typing import Any, ClassVar, Optional

import numpy as np
import torch

from mvbo.baselines.mcbo_baseline import _MCBOBaseline, _install_gpytorch_compat_shim


class _TabPFNMcboBaseline(_MCBOBaseline):
    """Base class for TabPFN+MCBO baselines.

    Overrides ``run()`` only to install our custom TabPFNBoBuilder before
    BoBuilder is imported. The rest of the ``_MCBOBaseline`` loop (search-space
    construction, init-phase + iter-phase logging) is inherited unchanged.
    """

    model_id: ClassVar[str] = "tabpfn"
    # TabPFN inference runs on the GPU; the parent's _resolve_device() falls
    # back to cpu (with a warning) when CUDA is unavailable, and the env
    # MVBO_MCBO_DEVICE overrides (set =cpu for a CPU smoke).
    mcbo_device: ClassVar[str] = "cuda"

    def run(self):
        # Install MCBO's compat shim before we touch any of its imports.
        _install_gpytorch_compat_shim()

        # Build the TabPFN model class now (mcbo is importable post-shim).
        TabPFNMcboModelClass = _make_tabpfn_mcbo_model_class()

        # Build the gradient-free interleaved-search acquisition optimizer class (see
        # mcbo_gradfree_is.py: the parent InterleavedSearchAcqOptimizer's numeric sub-step is a
        # silent no-op against a frozen, gradient-detached surrogate).
        from mvbo.baselines.mcbo_gradfree_is import make_gradfree_is_class

        GradFreeISClass = make_gradfree_is_class()

        # Patch BoBuilder.get_model to recognise model_id="tabpfn", and BoBuilder.get_acq_optim
        # to route acq_optim_name="is" through the gradient-free variant, before parent .run()
        # builds the optimiser.
        from mcbo.optimizers.bo_builder import BoBuilder, DEFAULT_ACQ_OPTIM_IS_KWARGS

        original_get_model = BoBuilder.get_model
        original_get_acq_optim = BoBuilder.get_acq_optim

        @staticmethod
        def patched_get_model(search_space, model_id, **model_kwargs):
            if model_id == "tabpfn":
                return TabPFNMcboModelClass(
                    search_space=search_space, num_out=1, **model_kwargs
                )
            return original_get_model(search_space, model_id, **model_kwargs)

        @staticmethod
        def patched_get_acq_optim(search_space, acq_optim_name, device,
                                  input_constraints=None, **acq_optim_kwargs):
            if acq_optim_name == "is":
                kwargs = DEFAULT_ACQ_OPTIM_IS_KWARGS.copy()
                kwargs.update(acq_optim_kwargs)
                return GradFreeISClass(
                    search_space=search_space,
                    input_constraints=input_constraints,
                    **kwargs
                )
            return original_get_acq_optim(
                search_space, acq_optim_name, device,
                input_constraints=input_constraints, **acq_optim_kwargs
            )

        BoBuilder.get_model = patched_get_model
        BoBuilder.get_acq_optim = patched_get_acq_optim
        try:
            return super().run()
        finally:
            BoBuilder.get_model = original_get_model
            BoBuilder.get_acq_optim = original_get_acq_optim


class TabPFNCasmoTRBaseline(_TabPFNMcboBaseline):
    """TabPFN surrogate + Interleaved-Search acquisition optimizer + Trust Region.

    Same wrapper as Casmopolitan, with TabPFN replacing the GP+overlap surrogate.
    """

    surrogate_label = "tabpfn_casmo_tr"
    acq_opt_id = "is"
    acq_func_id = "ei"
    tr_id = "basic"

    @property
    def name(self) -> str:
        return "tabpfn_casmo_tr"


class TabPFNGATRBaseline(_TabPFNMcboBaseline):
    """TabPFN surrogate + Genetic-Algorithm acquisition optimizer + Trust Region.

    Same wrapper as mat52_hed_ga_tr (the SOTA mixed-var BO from MCBO Appendix
    D.2), with TabPFN replacing the GP+HED surrogate.
    """

    surrogate_label = "tabpfn_ga_tr"
    acq_opt_id = "ga"
    acq_func_id = "ei"
    tr_id = "basic"

    @property
    def name(self) -> str:
        return "tabpfn_ga_tr"


# ---------------------------------------------------------------------------
# TabPFN-as-MCBO-model adapter
# ---------------------------------------------------------------------------

def _make_tabpfn_mcbo_model_class():
    """Lazy-construct the adapter class so MCBO is imported only when needed."""
    _install_gpytorch_compat_shim()
    from mcbo.models.model_base import ModelBase

    from mvbo.surrogates.tabpfn_surrogate import TabPFNSurrogate

    class TabPFNMcboModel(ModelBase):
        """Wrap mvbo's TabPFNSurrogate to expose MCBO's ModelBase API."""

        supports_cuda = True    # TabPFN inference can run on the GPU (see .to())
        support_ts = True       # TabPFN gives full bar distribution → can sample
        support_grad = False    # TabPFN does not expose grad d_mu / d_x
        support_multi_output = False
        support_warm_start = False
        ensemble = False

        @property
        def name(self) -> str:
            return "tabpfn"

        def __init__(self, search_space, num_out: int = 1,
                     dtype: torch.dtype = torch.float64,
                     device: torch.device = torch.device("cpu"),
                     **kwargs):
            super().__init__(
                search_space=search_space, num_out=num_out,
                dtype=dtype, device=device, **kwargs,
            )
            self._n_estimators = int(kwargs.get("n_estimators", 8))
            self._backend = str(kwargs.get("backend", "tabpfn"))
            self._tab = TabPFNSurrogate(
                device=str(device), n_estimators=self._n_estimators, backend=self._backend,
            )
            self._fit_y_mean: torch.Tensor = torch.tensor(0.0, dtype=dtype)
            self._fit_y_std: torch.Tensor = torch.tensor(1.0, dtype=dtype)

        # MCBO requires y_to_fit_y / fit_y_to_y to standardise targets in [0, 1]-ish range
        def y_to_fit_y(self, y: torch.Tensor) -> torch.Tensor:
            self._fit_y_mean = y.mean(axis=0)
            std = y.std(axis=0)
            # NaN-safe: unbiased std of a SINGLE row is NaN, and `NaN < 1e-6` is
            # False, so the old floor guard passed the NaN through — the n=1
            # guided-restart buffer then standardised to all-NaN and TabPFN-v3
            # rejected "Input y contains NaN" one step after the shape guard
            # fixed the n>=2 rejection (job 21029339, 3/10 failures, 2026-08-23).
            # A finite floor of 1.0 makes the single observation standardise to
            # 0.0 — the constant-mean posterior, same semantics as the shape
            # guard below — and catches degenerate std from any other route too.
            std = torch.where(torch.isfinite(std) & (std >= 1e-6),
                              std, torch.ones_like(std))
            self._fit_y_std = std
            return (y - self._fit_y_mean) / self._fit_y_std

        def fit_y_to_y(self, fit_y: torch.Tensor) -> torch.Tensor:
            return fit_y * self._fit_y_std + self._fit_y_mean

        def fit(self, x: torch.Tensor, y: torch.Tensor, **kwargs) -> Optional[list[float]]:
            self.x = x
            self._y = y
            self.fit_y = self.y_to_fit_y(y)
            cat_dims = list(self.nominal_dims)  # MCBO's notion of categoricals
            fit_x, fit_fy = x, self.fit_y
            if fit_x.shape[0] == 1:
                # Casmopolitan's guided restart refits the surrogate on the restart
                # buffer, which can hold a SINGLE point after a TR collapse. A GP
                # fits n=1; TabPFN-v3's input validation requires n>=2 and raised
                # TabPFNValidationError here on 24/110 coupled GA-graft runs
                # (2026-08-22, ~iter 130-160, cell-dependent only through TR-collapse
                # frequency). Duplicate the row into a degenerate 2-row context — a
                # constant-mean posterior, the GP-with-1-point analogue. self.x and
                # self._y keep the true observation count for MCBO's bookkeeping.
                fit_x = torch.cat([fit_x, fit_x], dim=0)
                fit_fy = torch.cat([fit_fy, fit_fy], dim=0)
            self._tab.fit(fit_x, fit_fy, cat_dims=cat_dims)
            return None  # No loss curve to report

        def predict(self, x: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
            """Return (mean, variance) in the *standardised* fit_y space.

            MCBO's acquisition functions expect predictions in fit_y space; the
            surrogate must return them in the same space it was fitted in.
            """
            # Layer 3 of the wrapper contract (2026-08-23, job 21030797 traceback):
            # MCBO's acq path casts candidates to ITS dtype -- float64 -- before
            # model.predict (acq_base.py:155 `x.to(device, dtype)`), and TabPFN-v3's
            # BarDistribution buffers are float32, so float64 logits meet a float32
            # buffer inside criterion.variance (bar_distribution.py:632,
            # `p @ bucket_mean_of_square`, addmv Double/Float/Double). The float64
            # casts in tabpfn_surrogate.predict wrap the RESULT and cannot reach a
            # failure inside the call. Restart-specific because suggest_new_tr is the
            # only path that calls acq_func on candidates it built itself; the GA
            # path feeds float32. Cast at the boundary: TabPFN speaks float32 in,
            # and the wrapper hands MCBO float64 out (the casts below/downstream).
            # Provably inert for completed runs: a float64 input always dies at this
            # site, so any surviving trajectory never carried one.
            if x.dtype != torch.float32:
                x = x.to(dtype=torch.float32)
            mu_fit, var_fit = self._tab.predict(x)
            if mu_fit.dim() == 1:
                mu_fit = mu_fit.unsqueeze(-1)
            if var_fit.dim() == 1:
                var_fit = var_fit.unsqueeze(-1)
            # TabPFNSurrogate.predict hard-returns CPU tensors (.detach().cpu());
            # MCBO's acquisition optimiser runs on the model device (cuda when
            # mcbo_device='cuda'), so coerce predictions back to the query
            # device to avoid "tensors on cuda:0 and cpu" mismatches.
            return mu_fit.to(x.device), var_fit.to(x.device)

        @property
        def noise(self) -> torch.Tensor:
            """Estimated noise variance (per output).

            TabPFN's predictive variance already absorbs both epistemic and
            aleatoric noise, so we return a small fixed value to avoid the
            acquisition function double-counting noise. Matches the order of
            magnitude of MCBO's GP `noise_lb=1e-5`.
            """
            return torch.full((self.num_out,), 1e-5, dtype=self.dtype, device=self.device)

        def to(self, device=None, dtype=None) -> "TabPFNMcboModel":
            if device is not None:
                self.device = device
                # Re-bind the TabPFN surrogate to the new device so MCBO's
                # model.to(cuda) actually moves inference onto the GPU. The
                # heavy TabPFN model is loaded lazily at fit(), so rebuilding
                # the wrapper here is cheap.
                self._tab = TabPFNSurrogate(
                    device=str(device), n_estimators=self._n_estimators,
                    backend=self._backend,
                )
            if dtype is not None:
                self.dtype = dtype
            return self

    return TabPFNMcboModel


# Public accessor for the model class — call this at runtime; do not store
# at import time, because mcbo isn't importable until the gpytorch compat
# shim has been installed.
def get_tabpfn_mcbo_model_class():
    """Return the TabPFNMcboModel class. Installs the gpytorch shim if needed."""
    _install_gpytorch_compat_shim()
    return _make_tabpfn_mcbo_model_class()


class TabPFNGANoTRBaseline(_TabPFNMcboBaseline):
    """Frozen TabPFN + GA acquisition optimizer, TRUST REGION REMOVED. The FM half of NL-4.

    Single deviation from `TabPFNGATRBaseline`: `tr_id = None`. See
    `mcbo_baseline.GPHedGANoTRBaseline` for why this arm exists and what its pairing
    discriminates -- the two carry the SAME single deviation, which is what makes the
    double difference against the confined result interpretable.

    Cost is unmeasured on this path (no TR means the search region never shrinks). Gate one
    seed before sizing an array; do not inherit `tabpfn_ga_tr`'s 2.6 s/iter.
    """

    surrogate_label = "tabpfn_ga_notr"
    acq_opt_id = "ga"
    acq_func_id = "ei"
    tr_id = None

    @property
    def name(self) -> str:
        return "tabpfn_ga_notr"


__all__ = [
    "TabPFNCasmoTRBaseline",
    "TabPFNGATRBaseline",
    "get_tabpfn_mcbo_model_class",
]
