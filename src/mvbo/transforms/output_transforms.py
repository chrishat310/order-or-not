"""Output transform pipeline for Bayesian optimization."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import torch
from scipy.stats import norm


class OutputTransform(ABC):
    @abstractmethod
    def fit(self, y: torch.Tensor) -> None: ...

    @abstractmethod
    def transform(self, y: torch.Tensor) -> torch.Tensor: ...

    @abstractmethod
    def untransform(self, y: torch.Tensor) -> torch.Tensor: ...

    @abstractmethod
    def untransform_posterior(
        self, mean: torch.Tensor, var: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


class Standardize(OutputTransform):
    """Zero-mean, unit-variance standardization."""

    def __init__(self) -> None:
        self.mean_: float = 0.0
        self.std_: float = 1.0

    def fit(self, y: torch.Tensor) -> None:
        self.mean_ = float(y.mean())
        self.std_ = max(float(y.std()), 1e-8)

    def transform(self, y: torch.Tensor) -> torch.Tensor:
        return (y - self.mean_) / self.std_

    def untransform(self, y: torch.Tensor) -> torch.Tensor:
        return y * self.std_ + self.mean_

    def untransform_posterior(
        self, mean: torch.Tensor, var: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return mean * self.std_ + self.mean_, var * self.std_ ** 2


class RankNormalize(OutputTransform):
    """Map observed values to normal scores via empirical rank (Gaussian copula).

    Transform: rank → (rank / (n+1)) → Φ⁻¹
    Untransform: invert via empirical quantile interpolation.
    """

    def __init__(self) -> None:
        self._y_sorted: np.ndarray | None = None
        self._n: int = 0

    def fit(self, y: torch.Tensor) -> None:
        self._n = y.shape[0]
        self._y_sorted = np.sort(y.detach().cpu().numpy())

    def transform(self, y: torch.Tensor) -> torch.Tensor:
        y_np = y.detach().cpu().numpy()
        n = self._n
        # Rank (1-based) for each element via searchsorted on sorted training values
        ranks = np.searchsorted(self._y_sorted, y_np, side="left") + 1
        ranks = np.clip(ranks, 1, n)
        quantiles = ranks / (n + 1)
        scores = norm.ppf(quantiles)
        return torch.tensor(scores, dtype=y.dtype)

    def untransform(self, y: torch.Tensor) -> torch.Tensor:
        y_np = y.detach().cpu().numpy()
        n = self._n
        quantiles = norm.cdf(y_np)
        # Invert via empirical quantile grid
        grid_q = np.arange(1, n + 1) / (n + 1)
        untransformed = np.interp(quantiles, grid_q, self._y_sorted)
        return torch.tensor(untransformed, dtype=y.dtype)

    def untransform_posterior(
        self, mean: torch.Tensor, var: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        untransformed_mean = self.untransform(mean)
        empirical_std = float(np.std(self._y_sorted))
        return untransformed_mean, var * empirical_std ** 2


class LogTransform(OutputTransform):
    """log(y - min(y) + epsilon) transform; useful for skewed positive objectives.

    Untransform: exp(y_t) + y_min - epsilon
    """

    def __init__(self, epsilon: float = 1e-6) -> None:
        self.epsilon = epsilon
        self._y_min: float = 0.0

    def fit(self, y: torch.Tensor) -> None:
        self._y_min = float(y.min())

    def transform(self, y: torch.Tensor) -> torch.Tensor:
        return torch.log(y - self._y_min + self.epsilon)

    def untransform(self, y: torch.Tensor) -> torch.Tensor:
        return torch.exp(y) + self._y_min - self.epsilon

    def untransform_posterior(
        self, mean: torch.Tensor, var: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.untransform(mean), var  # variance untransform is approximate


class HEBOPowerTransform(OutputTransform):
    """HEBO's output warp — the second half of "input AND output warping".

    Cowen-Rivers et al. (2022), JAIR 74, 1269-1349. Reproduces
    ``hebo/optimizers/hebo.py:124-135`` exactly:

    1. divide y by ``y.std()`` FIRST (HEBO scales, then warps);
    2. Box-Cox if ``y.min() > 0``, else Yeo-Johnson;
    3. if Box-Cox produced ``std < 0.5``, retry with Yeo-Johnson;
    4. if the result still has ``std < 0.5``, the transform is declared failed
       and HEBO falls back to **raw y** (its bare ``except`` branch) — not to a
       standardized y. Reproduced, because the fallback changes what the GP
       sees and a "more sensible" fallback would make this a different arm.

    Why this exists: `hebo_gp` applies this warp and `hebo_gp_ei` does not, so
    it is one of the hidden factors inside the +0.354 acquisition-machinery
    contrast. Pairing `hebo_gp_ei` with and without this transform isolates it.
    """

    def __init__(self, min_std: float = 0.5) -> None:
        self.min_std = min_std
        self._scale: float = 1.0
        self._pt = None          # None => failed => passthrough on RAW y (HEBO's fallback)
        self.method_: str = "raw"

    def fit(self, y: torch.Tensor) -> None:
        from sklearn.preprocessing import PowerTransformer

        y_np = y.detach().cpu().numpy().reshape(-1, 1).astype(np.float64)
        self._scale = max(float(y.std()), 1e-8)
        ys = y_np / self._scale
        self._pt, self.method_ = None, "raw"

        def _try(method: str):
            pt = PowerTransformer(method=method, standardize=True).fit(ys)
            return pt, float(np.std(pt.transform(ys)))

        try:
            if float(y.min()) <= 0.0:
                pt, std = _try("yeo-johnson")
                method = "yeo-johnson"
            else:
                pt, std = _try("box-cox")
                method = "box-cox"
                if std < self.min_std:
                    pt, std = _try("yeo-johnson")
                    method = "yeo-johnson"
            if std < self.min_std:
                return  # stays raw — HEBO's "Power transformation failed" path
            self._pt, self.method_ = pt, method
        except Exception:
            return  # stays raw

    def transform(self, y: torch.Tensor) -> torch.Tensor:
        if self._pt is None:
            return y
        y_np = y.detach().cpu().numpy().reshape(-1, 1).astype(np.float64) / self._scale
        out = self._pt.transform(y_np).reshape(-1)
        return torch.tensor(out, dtype=y.dtype, device=y.device)

    def untransform(self, y: torch.Tensor) -> torch.Tensor:
        if self._pt is None:
            return y
        y_np = y.detach().cpu().numpy().reshape(-1, 1).astype(np.float64)
        out = self._pt.inverse_transform(y_np).reshape(-1) * self._scale
        return torch.tensor(out, dtype=y.dtype, device=y.device)

    def untransform_posterior(
        self, mean: torch.Tensor, var: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Same treatment as LogTransform: the mean maps through the monotone
        # inverse, the variance untransform is approximate (a power transform is
        # nonlinear, so there is no exact pushforward of a Gaussian).
        return self.untransform(mean), var


class IdentityOutputTransform(OutputTransform):
    """No-op output transform — pass y / posterior through unchanged."""

    def fit(self, y: torch.Tensor) -> None:
        pass

    def transform(self, y: torch.Tensor) -> torch.Tensor:
        return y

    def untransform(self, y: torch.Tensor) -> torch.Tensor:
        return y

    def untransform_posterior(
        self, mean: torch.Tensor, var: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return mean, var


# ---------------------------------------------------------------------------
# Registry — name -> OutputTransform class. Lets a BO method pick its y-side
# transform by string (e.g. ``configs/method/*.yaml: output_transform: rank``)
# and makes adding a framework's contribution (HEBO's Yeo-Johnson power
# transform, …) a one-class-plus-one-registry-line change. See
# ``docs/migration_method_registry.md``.
# ---------------------------------------------------------------------------

OUTPUT_TRANSFORM_REGISTRY: dict[str, type[OutputTransform]] = {
    "standardize": Standardize,
    "rank": RankNormalize,
    "log": LogTransform,
    "hebo_power": HEBOPowerTransform,
    "none": IdentityOutputTransform,
}


def get_output_transform(name: str, **kwargs) -> OutputTransform:
    """Instantiate a registered output transform by name (kwargs forwarded to ``__init__``)."""
    if name not in OUTPUT_TRANSFORM_REGISTRY:
        raise ValueError(
            f"Unknown output transform {name!r}. "
            f"Choose from: {sorted(OUTPUT_TRANSFORM_REGISTRY)}"
        )
    return OUTPUT_TRANSFORM_REGISTRY[name](**kwargs)
