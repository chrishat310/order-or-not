"""TabPFN 2.5 surrogate wrapper for mixed-variable BO."""

from __future__ import annotations

import logging
import os
import warnings
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.modules.transformer as torch_transformer

from mvbo.surrogates.base import BaseSurrogate

logger = logging.getLogger(__name__)


class TabPFNVersionError(RuntimeError):
    """Fitted TabPFN model version contradicts MVBO_TABPFN_EXPECT.

    A dedicated class so baseline-level `except Exception` fallbacks (e.g.
    TuRBO's degenerate-input guard) can re-raise it instead of silently
    degrading the arm to random sampling with the wrong model."""


def _stamp_model_version_to_wandb(resolved: str) -> None:
    """Record the fitted-model version ("v2"/"v3") in the wandb run CONFIG.

    Config, not summary: the cache builder reads provenance from the config
    (`cfg.get("tabpfn_model_version")` in scripts/build_v3_cache.py) and
    scripts/fetch_v3_suite.py gates on `run.config["tabpfn_model_version"]`, so
    a summary stamp would not be picked up.

    Before this, no run stamped the key at all, and provenance for the frozen
    corpus had to be recovered by scraping the guard line out of each run's
    stdout. This closes that gap going
    forward; it does not retro-fill existing runs.

    Silent no-op when wandb is absent or no run is active, so unit tests and
    offline use are unaffected. Idempotent via a config read-back rather than a
    module flag, so a process running several runs stamps each of them.
    """
    try:
        import wandb
    except ImportError:
        return
    run = getattr(wandb, "run", None)
    if run is None:
        return
    try:
        if run.config.get("tabpfn_model_version") == resolved:
            return
        run.config.update({"tabpfn_model_version": resolved}, allow_val_change=True)
    except Exception as e:  # never let provenance bookkeeping kill a run
        logger.warning("could not stamp tabpfn_model_version to wandb: %s", e)


def _warn_if_nonascending_borders(borders: object) -> None:
    """Warn if a bar distribution's bucket borders are not ascending.

    tabpfn<8.2.0 has a bug in ``_repair_borders`` that can move a negative
    top border downward (``borders[-1] *= 2``), silently producing
    non-ascending borders and corrupting the top bucket's mean/variance.
    tabpfn does not validate this itself, so it fails silently. This is
    detection only — we never repair the borders, since doing so would mask
    the underlying bug instead of surfacing it.

    Defensive: no-ops if ``borders`` is None or too short to compare.
    """
    if borders is None:
        return
    borders_t = torch.as_tensor(borders)
    if borders_t.numel() < 2:
        return
    if torch.any(borders_t[1:] < borders_t[:-1]):
        warnings.warn(
            "TabPFNSurrogate: non-ascending bar-distribution borders detected "
            "— tabpfn _repair_borders bug (#1127, fixed in tabpfn 8.2.0); "
            "top-bucket statistics may be corrupted.",
            stacklevel=2,
        )


class TabPFNSurrogate(BaseSurrogate):
    """TabPFN 2.5 surrogate model.

    TabPFN outputs a bar distribution (a discrete approximation of the
    predictive distribution over a fixed grid of bin centres). This surrogate:

    1. Wraps TabPFNRegressor from the `tabpfn` package.
    2. Exposes mean/variance via predict() for EI and UCB acquisition.
    3. Exposes the full bar distribution via predict_distribution() for
       Thompson Sampling and exact EI (see PFNs4BO, Appendix F).

    Categorical inputs are handled natively by TabPFN's tokenizer when the
    input DataFrame has categorical dtype columns. Integer categorical indices
    (as produced by MixedVariableSearchSpace) are converted to the appropriate
    dtype before calling fit/predict.

    Backends:
    - ``tabpfn``: current `tabpfn.TabPFNRegressor` path.
    - ``botorch_pfn``: BoTorch community PFN model (`PFNModel`) for BoTorch
      acquisition/optimisation.
    """

    def __init__(
        self,
        device: str = "cpu",
        n_estimators: int = 8,
        backend: str = "tabpfn",
        use_categorical_features: bool = True,
        model_path: str | None = None,
        fit_mode: str | None = None,
    ) -> None:
        """Create a TabPFN surrogate.

        Args:
            device: Device string passed to TabPFNRegressor ("cpu" or "cuda").
            n_estimators: Number of ensemble members for TabPFN.
            backend: Either "tabpfn" (default) or "botorch_pfn".
            use_categorical_features: If True (default), pass cat_dims to
                TabPFNRegressor via ``categorical_features_indices`` so declared
                categoricals (incl. those with >=4 levels) go through TabPFN's
                categorical pipeline. If False, leave it unset — TabPFN then
                auto-infers only num_distinct<4 columns as categorical and
                routes the rest through the numerical pipeline (the pre-fix
                behaviour; kept for the T4 categorical-encoding ablation).
            model_path: TabPFN-v3-only knob. When set (any of: ``"auto"``, a
                path to a `.ckpt` file, or a list thereof), forwarded to
                ``TabPFNRegressor(model_path=...)``. Defaults to ``None`` so
                we let TabPFN pick its own default (``"auto"`` in v3, the
                v2-reg checkpoint in v2). Silently ignored on tabpfn<8 since
                the v2 constructor does not accept the kwarg.
            fit_mode: TabPFN-v3-only knob. One of ``"low_memory"``,
                ``"fit_preprocessors"`` (v3 default), ``"fit_with_cache"``,
                ``"batched"``. Same silent-ignore-on-v2 contract as
                ``model_path``.
        """
        if backend not in {"tabpfn", "botorch_pfn"}:
            raise ValueError(
                f"backend must be one of 'tabpfn' or 'botorch_pfn', got {backend!r}"
            )

        self.device = device
        self.n_estimators = n_estimators
        self.backend = backend
        self.use_categorical_features = use_categorical_features
        # MVBO_TABPFN_MODEL_PATH provides a global default (e.g. "v3-default"
        # for the v3 re-baseline) reaching ALL construction sites — the TuRBO
        # and MCBO baselines build their surrogate without config threading, so
        # an explicit arg wins but the env var covers every arm uniformly.
        import os
        self.model_path = (
            model_path if model_path is not None
            else (os.environ.get("MVBO_TABPFN_MODEL_PATH") or None)
        )
        # MVBO_TABPFN_FIT_MODE and MVBO_TABPFN_DEVICE follow the same rule as
        # MVBO_TABPFN_MODEL_PATH above, and for the same reason: the TuRBO and MCBO
        # baselines construct this surrogate with no config threading, so a per-arm
        # Hydra override cannot reach them. Standing project rule (2026-08-20): frozen
        # TabPFN arms run on GPU with the KV cache on, always. An explicit argument
        # still wins; the env var only supplies a default.
        #
        # DEVICE is the one case where the env var also overrides an explicit "cpu",
        # because "cpu" is the constructor's own fallback rather than a considered
        # choice -- tabpfn_mcbo_baseline builds its model with device=torch.device("cpu")
        # as a signature default. A caller that genuinely wants CPU sets the env var to
        # "cpu". Both resolutions are logged, so a run never silently changes hardware.
        self.fit_mode = (
            fit_mode if fit_mode is not None
            else (os.environ.get("MVBO_TABPFN_FIT_MODE") or None)
        )
        _dev_env = os.environ.get("MVBO_TABPFN_DEVICE")
        if _dev_env and str(self.device) in ("cpu", "None", ""):
            logger.info(
                "TabPFN device: %r -> %r (MVBO_TABPFN_DEVICE)", str(self.device), _dev_env
            )
            self.device = _dev_env
        if self.fit_mode is not None:
            logger.info("TabPFN fit_mode: %r", self.fit_mode)
        self._model = None
        self.model = None
        self.resolved_model_version: str | None = None
        self._cat_dims: list[int] = []
        self._is_fitted: bool = False
        self._best_f: float | None = None

    def _patch_pfns4bo_torch_compat(self) -> None:
        """Expose legacy transformer symbols expected by pfns4bo checkpoints."""
        setattr(torch_transformer, "Optional", Optional)
        setattr(torch_transformer, "Tensor", torch.Tensor)
        setattr(torch_transformer, "Module", nn.Module)
        setattr(torch_transformer, "MultiheadAttention", nn.MultiheadAttention)
        setattr(torch_transformer, "Linear", nn.Linear)
        setattr(torch_transformer, "Dropout", nn.Dropout)
        setattr(torch_transformer, "LayerNorm", nn.LayerNorm)

    def fit(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        cat_dims: list[int] | None = None,
        cat_cardinalities: list[int] | None = None,
        int_dims: list[int] | None = None,
        int_cardinalities: list[int] | None = None,
    ) -> None:
        """Fit TabPFN to observations.

        ``int_dims`` / ``int_cardinalities`` are accepted for signature
        compatibility with :class:`BaseSurrogate` but ignored — TabPFN
        treats integer columns as numerical features.


        Args:
            X: (n, d) training inputs.
            y: (n,) or (n, 1) training targets.
            cat_dims: Indices of categorical columns. Forwarded to TabPFN via
                `categorical_features_indices` so the auto-inference (which only
                marks a column categorical when num_distinct < 4 by default) is
                bypassed; without this, cats with 4+ levels silently route to the
                numerical pipeline. The int->float32 cast is also retained so
                TabPFN's downstream type checks see integer-valued floats.
            cat_cardinalities: Not used directly; categorical handling is implicit.
        """
        self._configure_access_token()
        self._cat_dims = cat_dims or []

        if y.dim() > 1:
            y = y.squeeze(-1)

        # Keep the incumbent in the current training target space.
        self._best_f = float(y.min().item())

        if self.backend == "tabpfn":
            try:
                from tabpfn import TabPFNRegressor
            except ImportError as e:
                raise ImportError(
                    "tabpfn package is required. Ensure the vendored src/tabpfn is present "
                    "or install with: pip install tabpfn>=2.5"
                ) from e

            X_np = X.detach().cpu().numpy().astype(np.float32)
            y_np = y.detach().cpu().numpy().astype(np.float32)

            for col in self._cat_dims:
                X_np[:, col] = X_np[:, col].astype(int).astype(np.float32)

            # Build constructor kwargs. ``model_path`` / ``fit_mode`` are v3
            # additions — introspect the constructor and pass only what it
            # accepts, so this code path works against tabpfn>=2.5 OR tabpfn>=8
            # without branching on package version.
            kwargs: dict = dict(
                device=self.device,
                n_estimators=self.n_estimators,
                categorical_features_indices=(
                    self._cat_dims
                    if (self._cat_dims and self.use_categorical_features)
                    else None
                ),
            )
            import inspect
            sig = inspect.signature(TabPFNRegressor.__init__)
            if self.model_path is not None and "model_path" in sig.parameters:
                # Sentinel "v3-default": pass model_path=None so the pip-8.x
                # package resolves via settings.tabpfn.model_version (V3).
                # NB the constructor default "auto" resolves BY FILENAME and
                # falls through to V2 — None is the only route to V3 defaults.
                kwargs["model_path"] = (
                    None if self.model_path == "v3-default" else self.model_path
                )
            if self.fit_mode is not None and "fit_mode" in sig.parameters:
                kwargs["fit_mode"] = self.fit_mode
            if "inference_precision" in sig.parameters:
                # tabpfn 8.2.0 defaults to bf16 autocast on modern CPUs
                # (#1122/#1123); the frozen v3 corpus ran 8.0.x fp32. Pin fp32
                # so instrument numerics don't drift with package/hardware.
                kwargs["inference_precision"] = torch.float32

            self._model = TabPFNRegressor(**kwargs)
            self._model.fit(X_np, y_np)
            self._assert_expected_model_version()
            self.model = None
        else:
            try:
                from botorch_community.models.prior_fitted_network import (
                    ModelPaths,
                    PFNModel,
                )
            except ImportError as e:
                raise ImportError(
                    "BoTorch PFN backend requires botorch_community and pfns support. "
                    "Install with: pip install pfns>=0.4.2"
                ) from e

            self._patch_pfns4bo_torch_compat()

            class _CompatPFNModel(PFNModel):
                @property
                def num_outputs(self) -> int:  # pragma: no cover - trivial shim
                    return 1

                def pfn_predict(self, X, train_X, train_Y):  # pragma: no cover - exercised indirectly
                    if not self.batch_first:
                        X = X.transpose(0, 1)
                        train_X = train_X.transpose(0, 1)
                        train_Y = train_Y.transpose(0, 1)

                    param = next(self.pfn.parameters())
                    dtype = param.dtype
                    device = param.device
                    X = X.to(device=device, dtype=dtype)
                    train_X = train_X.to(device=device, dtype=dtype)
                    train_Y = train_Y.to(device=device, dtype=dtype)

                    logits = self.pfn(
                        train_X,
                        train_Y,
                        X,
                        **self.constant_model_kwargs,
                    )
                    if not self.batch_first:
                        logits = logits.transpose(0, 1)
                    logits = logits.to(X.dtype)

                    probabilities = logits.softmax(dim=-1)
                    return probabilities

            X_t = X.to(torch.float64)
            y_t = y.to(torch.float64).unsqueeze(-1)
            self._model = _CompatPFNModel(
                train_X=X_t,
                train_Y=y_t,
                checkpoint_url=ModelPaths.pfns4bo_hebo,
            ).float()
            self.model = self._model

        self._is_fitted = True

    def _configure_access_token(self) -> None:
        """Configure TabPFN access token from environment if available.

        TabPFN v2 may require a prior-labs access token in headless environments.
        We read it from TABPFN_TOKEN so cluster jobs can be launched safely with
        `export TABPFN_TOKEN=...`.
        """
        token = os.environ.get("TABPFN_TOKEN")
        if not token:
            return

        try:
            from tabpfn_client import set_access_token
        except ImportError:
            return

        set_access_token(token)

    def _assert_expected_model_version(self) -> None:
        """Enforce MVBO_TABPFN_EXPECT ("v2"/"v3") against the FITTED model.

        Resolves the version from the loaded network itself — parameter count
        and embedding signature — NEVER from package metadata: the pip version
        does not determine the weights (the repo vendors a v2 fork that shadows
        pip, and pip-8.x's default model_path="auto" also resolves to v2).
        v2 regressor ≈ 11.1M params ("encoder.*"); v3 ≈ 58.3M ("x_embed.*").
        Unset env → log-only, no enforcement.
        """
        expect = os.environ.get("MVBO_TABPFN_EXPECT", "").strip().lower()
        mod = getattr(self._model, "model_", None)
        if mod is None or not hasattr(mod, "parameters"):
            return
        n_params = sum(p.numel() for p in mod.parameters())
        first = next(iter(n for n, _ in mod.named_parameters()), "")
        resolved = "v2" if n_params < 30e6 else "v3"
        logger.info(
            "TabPFN fitted model: %.1fM params, first param %r -> resolved %s",
            n_params / 1e6, first, resolved,
        )
        self.resolved_model_version = resolved
        _stamp_model_version_to_wandb(resolved)
        if expect in {"v2", "v3"} and resolved != expect:
            raise TabPFNVersionError(
                f"MVBO_TABPFN_EXPECT={expect} but the FITTED model resolves to "
                f"{resolved} ({n_params/1e6:.1f}M params, first param {first!r}). "
                f"Package metadata is not trustworthy here — check the import "
                f"path (vendored src/tabpfn fork vs pip) and model_path routing."
            )

    def predict(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (mean, variance) from the predictive distribution."""
        dist = self.predict_distribution(X)

        if self.backend == "tabpfn":
            criterion = dist["criterion"]
            logits = dist["logits"]
            _warn_if_nonascending_borders(getattr(criterion, "borders", None))
            mean = torch.as_tensor(criterion.mean(logits).detach().cpu(), dtype=torch.float64)
            variance = torch.as_tensor(criterion.variance(logits).detach().cpu(), dtype=torch.float64)
            return mean, variance

        borders = torch.as_tensor(dist.borders, dtype=torch.float64)
        _warn_if_nonascending_borders(borders)
        probabilities = torch.as_tensor(dist.probabilities, dtype=torch.float64)
        if probabilities.ndim == 3 and probabilities.shape[0] == 1:
            probabilities = probabilities.squeeze(0)

        bucket_widths = borders[1:] - borders[:-1]
        bucket_means = borders[:-1] + bucket_widths / 2.0
        mean = probabilities @ bucket_means
        variance = (probabilities * (bucket_means - mean.unsqueeze(-1)) ** 2).sum(dim=-1)
        return mean.squeeze(-1), variance.squeeze(-1)

    def predict_distribution(self, X: torch.Tensor) -> object:
        """Return the full predictive distribution.

        Returns:
            Either the TabPFN debug output dict or a BoTorch BoundedRiemannPosterior.
        """
        if not self._is_fitted or self._model is None:
            raise RuntimeError("TabPFNSurrogate must be fitted before calling predict_distribution().")

        if self.backend == "tabpfn":
            X_np = X.detach().cpu().numpy().astype(np.float32)
            for col in self._cat_dims:
                X_np[:, col] = X_np[:, col].astype(int).astype(np.float32)

            import inspect
            # The vendored fork's predict() takes best_f (for its custom
            # output_type='ei'); the pip package's does not — pass it only
            # where accepted so both backends work.
            if "best_f" in inspect.signature(self._model.predict).parameters:
                dist = self._model.predict(X_np, output_type="full", best_f=self._best_f)
            else:
                dist = self._model.predict(X_np, output_type="full")
            if isinstance(dist, dict):
                _warn_if_nonascending_borders(getattr(dist.get("criterion"), "borders", None))
            else:
                _warn_if_nonascending_borders(getattr(dist, "borders", None))
            return dist

        posterior = self._model.posterior(X.to(torch.float32))
        _warn_if_nonascending_borders(getattr(posterior, "borders", None))
        return posterior
