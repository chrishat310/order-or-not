"""Input transform pipeline for Bayesian optimization."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class InputTransform(ABC):
    @abstractmethod
    def fit(
        self,
        X: torch.Tensor,
        cat_dims: list[int],
        cont_dims: list[int],
    ) -> None: ...

    @abstractmethod
    def transform(self, X: torch.Tensor) -> torch.Tensor: ...

    @abstractmethod
    def untransform(self, X: torch.Tensor) -> torch.Tensor: ...


class ContinuousNormalizer(InputTransform):
    """Min-max normalize continuous and integer dims to [0, 1].

    Categorical dims are left unchanged. Statistics are computed from the
    training data passed to fit().
    """

    def __init__(self) -> None:
        self._cont_dims: list[int] = []
        self._min: torch.Tensor | None = None
        self._range: torch.Tensor | None = None

    def fit(
        self,
        X: torch.Tensor,
        cat_dims: list[int],
        cont_dims: list[int],
    ) -> None:
        self._cont_dims = list(cont_dims)
        if not cont_dims:
            return
        idx = torch.tensor(cont_dims, dtype=torch.long)
        X_cont = X[:, idx]
        self._min = X_cont.min(dim=0).values
        self._range = (X_cont.max(dim=0).values - self._min).clamp(min=1e-8)

    def transform(self, X: torch.Tensor) -> torch.Tensor:
        if not self._cont_dims or self._min is None:
            return X
        X_out = X.clone()
        idx = torch.tensor(self._cont_dims, dtype=torch.long)
        X_out[:, idx] = ((X[:, idx] - self._min) / self._range).clamp(0.0, 1.0)
        return X_out

    def untransform(self, X: torch.Tensor) -> torch.Tensor:
        if not self._cont_dims or self._min is None:
            return X
        X_out = X.clone()
        idx = torch.tensor(self._cont_dims, dtype=torch.long)
        X_out[:, idx] = X[:, idx] * self._range + self._min
        return X_out


class IdentityInputTransform(InputTransform):
    """No-op input transform — pass X through unchanged."""

    def fit(self, X: torch.Tensor, cat_dims: list[int], cont_dims: list[int]) -> None:
        pass

    def transform(self, X: torch.Tensor) -> torch.Tensor:
        return X

    def untransform(self, X: torch.Tensor) -> torch.Tensor:
        return X


# ---------------------------------------------------------------------------
# Registry — name -> InputTransform class. Lets a BO method pick its x-side
# transform by string (e.g. ``configs/method/*.yaml: input_transform: normalize``)
# and makes adding a framework's contribution (HEBO's Kumaraswamy / Box-Cox
# input warping, …) a one-class-plus-one-registry-line change. See
# ``docs/migration_method_registry.md``.
# ---------------------------------------------------------------------------

INPUT_TRANSFORM_REGISTRY: dict[str, type[InputTransform]] = {
    "normalize": ContinuousNormalizer,
    "none": IdentityInputTransform,
}


def get_input_transform(name: str, **kwargs) -> InputTransform:
    """Instantiate a registered input transform by name (kwargs forwarded to ``__init__``)."""
    if name not in INPUT_TRANSFORM_REGISTRY:
        raise ValueError(
            f"Unknown input transform {name!r}. "
            f"Choose from: {sorted(INPUT_TRANSFORM_REGISTRY)}"
        )
    return INPUT_TRANSFORM_REGISTRY[name](**kwargs)
