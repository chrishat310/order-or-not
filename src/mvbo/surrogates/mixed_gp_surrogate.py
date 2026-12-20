"""BoTorch MixedSingleTaskGP surrogate for mixed-variable BO.

Wraps BoTorch's native mixed-variable GP in the BaseSurrogate interface so it
can be dropped into the existing BO loop alongside the in-repo GP and TabPFN
surrogates.

The kernel is a sum of:
  - Matern-5/2 ARD on continuous dimensions
  - Categorical kernel (delta kernel) on categorical dimensions
fitted via exact marginal log-likelihood (L-BFGS).
"""

from __future__ import annotations

import torch

from mvbo.surrogates.base import BaseSurrogate


class MixedGPSurrogate(BaseSurrogate):
    """BoTorch MixedSingleTaskGP wrapped as a BaseSurrogate.

    Args:
        num_restarts: Restarts for the MLL optimizer.
        raw_samples: Random restarts for initializing the MLL optimizer.
    """

    def __init__(self, num_restarts: int = 10, raw_samples: int = 128) -> None:
        self.num_restarts = num_restarts
        self.raw_samples = raw_samples
        self.model = None
        self._cat_dims: list[int] = []
        self._is_fitted: bool = False

    def fit(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        cat_dims: list[int] | None = None,
        cat_cardinalities: list[int] | None = None,
        int_dims: list[int] | None = None,
        int_cardinalities: list[int] | None = None,
    ) -> None:
        # int_dims / int_cardinalities accepted for BaseSurrogate signature
        # compatibility; MixedGP handles integers via continuous relaxation.
        from botorch.fit import fit_gpytorch_mll
        from botorch.models import MixedSingleTaskGP, SingleTaskGP
        from botorch.models.transforms.input import Normalize
        from botorch.models.transforms.outcome import Standardize
        from gpytorch.mlls import ExactMarginalLogLikelihood

        self._cat_dims = cat_dims or []

        train_X = X.to(torch.float64)
        train_Y = y.to(torch.float64)
        if train_Y.dim() == 1:
            train_Y = train_Y.unsqueeze(-1)

        if self._cat_dims:
            self.model = MixedSingleTaskGP(
                train_X=train_X,
                train_Y=train_Y,
                cat_dims=self._cat_dims,
                outcome_transform=Standardize(m=1),
            )
        else:
            # Integer-only or purely continuous benchmark — no Hamming kernel needed.
            self.model = SingleTaskGP(
                train_X=train_X,
                train_Y=train_Y,
                input_transform=Normalize(d=train_X.shape[-1]),
                outcome_transform=Standardize(m=1),
            )
        mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
        fit_gpytorch_mll(mll)
        self.model.eval()
        self._is_fitted = True

    def predict(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not self._is_fitted or self.model is None:
            raise RuntimeError("MixedGPSurrogate must be fitted before predict().")

        with torch.no_grad():
            post = self.model.posterior(X.to(torch.float64))
            mean = post.mean.squeeze(-1)       # (n,)
            var = post.variance.squeeze(-1)    # (n,)
        return mean, var
