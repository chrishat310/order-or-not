"""GP surrogate baseline using BoTorch MixedSingleTaskGP with optional manifold learning."""

from __future__ import annotations

import torch
import torch.nn as nn
from botorch.fit import fit_gpytorch_mll
from botorch.models import MixedSingleTaskGP, SingleTaskGP
from botorch.models.transforms.input import ChainedInputTransform, Normalize, Warp
from botorch.models.transforms.outcome import Standardize
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.priors import LogNormalPrior

from mvbo.surrogates.base import BaseSurrogate
from mvbo.surrogates.gp_plus_manifold import (
    CategoricalEmbeddingNet,
    compute_embedding_dim,
    one_hot_encode_categoricals,
    split_continuous_categorical,
)


class GPSurrogate(BaseSurrogate):
    """Vanilla GP surrogate via BoTorch with optional manifold learning.

    Uses MixedSingleTaskGP when categorical dimensions are present (applies
    a continuous relaxation over categoricals), and SingleTaskGP otherwise.

    With manifold learning enabled, categorical variables are embedded into a
    learned low-dimensional latent space via neural networks (inspired by GP+).

    Predictions are returned as (posterior mean, posterior variance).
    """

    def __init__(
        self,
        model_type: str = "single_task",
        use_manifold_learning: bool = False,
        manifold_embedding_dim: int | None = None,
        embedding_type: str = "deterministic",
        max_embedding_dim: int = 10,
        input_warp: bool = False,
    ) -> None:
        """Create a GP surrogate.

        Args:
            model_type: Which BoTorch GP to use. One of:
                - "single_task": always use SingleTaskGP
                - "mixed_single_task": always use MixedSingleTaskGP
                - "auto": MixedSingleTaskGP if categorical dims exist, else SingleTaskGP
            use_manifold_learning: If True, embed categorical variables into learned
                latent space via neural networks. If False, use continuous relaxation.
            manifold_embedding_dim: Dimension of learned embeddings. If None, auto-detect
                based on categorical cardinalities (max_cardinality - 1, bounded by max_embedding_dim).
            embedding_type: Type of embedding. One of:
                - "deterministic": Fixed embeddings via lookup tables
                - "probabilistic": VAE-style embeddings with sampling
            max_embedding_dim: Upper bound for auto-detected embedding dimension.
        """
        valid_model_types = {"single_task", "mixed_single_task", "auto"}
        if model_type not in valid_model_types:
            raise ValueError(
                f"Invalid model_type: {model_type!r}. "
                f"Expected one of {sorted(valid_model_types)}"
            )

        valid_embedding_types = {"deterministic", "probabilistic"}
        if embedding_type not in valid_embedding_types:
            raise ValueError(
                f"Invalid embedding_type: {embedding_type!r}. "
                f"Expected one of {sorted(valid_embedding_types)}"
            )

        self.model_type = model_type
        self.input_warp = input_warp
        self.model: MixedSingleTaskGP | SingleTaskGP | None = None
        self._cat_dims: list[int] = []
        self._cat_cardinalities: list[int] = []
        self._is_fitted: bool = False

        # Manifold learning parameters
        self.use_manifold_learning = use_manifold_learning
        self.manifold_embedding_dim = manifold_embedding_dim
        self.embedding_type = embedding_type
        self.max_embedding_dim = max_embedding_dim
        self.embedding_net: nn.Module | None = None
        self._computed_embedding_dim: int | None = None

    def fit(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        cat_dims: list[int] | None = None,
        cat_cardinalities: list[int] | None = None,
        int_dims: list[int] | None = None,
        int_cardinalities: list[int] | None = None,
    ) -> None:
        """Fit GP to observations.

        ``int_dims`` / ``int_cardinalities`` are accepted for signature
        compatibility with :class:`BaseSurrogate` but ignored — BoTorch's
        MixedSingleTaskGP handles integer dims via continuous relaxation
        plus rounding in the search space.


        Args:
            X: (n, d) training inputs.
            y: (n,) or (n, 1) training targets.
            cat_dims: Indices of categorical columns.
            cat_cardinalities: Number of categories per categorical dim.
        """
        self._cat_dims = cat_dims or []
        self._cat_cardinalities = cat_cardinalities or []

        # BoTorch expects (n, 1) targets
        if y.dim() == 1:
            y = y.unsqueeze(-1)

        X = X.to(torch.float64)
        y = y.to(torch.float64)

        # Decide which code path to use
        if self.use_manifold_learning:
            self._fit_with_manifold(X, y)
        else:
            self._fit_without_manifold(X, y)

    def _fit_without_manifold(self, X: torch.Tensor, y: torch.Tensor) -> None:
        """Fit GP without manifold learning (original code path)."""
        use_mixed = False
        if self.model_type == "mixed_single_task":
            use_mixed = True
        elif self.model_type == "single_task":
            use_mixed = False
        else:  # auto
            use_mixed = bool(self._cat_dims)

        if use_mixed:
            self.model = MixedSingleTaskGP(
                train_X=X,
                train_Y=y,
                cat_dims=self._cat_dims,
                outcome_transform=Standardize(m=1),
            )
        else:
            self.model = SingleTaskGP(
                train_X=X,
                train_Y=y,
                input_transform=self._build_input_transform(X.shape[-1]),
                outcome_transform=Standardize(m=1),
            )

        mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
        fit_gpytorch_mll(mll)
        self._is_fitted = True

    def _build_input_transform(self, d: int):
        """Normalize, optionally chained with a learnable Kumaraswamy input warp.

        When ``input_warp`` is set, attach ``Normalize -> Warp`` (per-dim
        Kumaraswamy CDF; LogNormal(0, 0.75**0.5) concentration priors — the
        BoTorch input-warping tutorial default, near-identity a priori). This
        is HEBO's warped-GP "prior" with the acquisition held at EI; the
        MACE-equipped sibling is ``hebo_pr`` in baselines/pr_baseline.py.
        All dims are warped (SingleTaskGP treats every dim as numerical, which
        matches HEBO's own integer-as-numerical treatment).
        """
        normalize = Normalize(d=d)
        if not self.input_warp:
            return normalize
        return ChainedInputTransform(
            normalize=normalize,
            warp=Warp(
                d=d,
                indices=list(range(d)),
                concentration1_prior=LogNormalPrior(0.0, 0.75 ** 0.5),
                concentration0_prior=LogNormalPrior(0.0, 0.75 ** 0.5),
            ),
        )

    def _fit_with_manifold(self, X: torch.Tensor, y: torch.Tensor) -> None:
        """Fit GP with learned manifold embeddings for categorical variables."""
        # Validate that we have categorical dimensions to embed
        if not self._cat_dims or not self._cat_cardinalities:
            raise ValueError(
                "use_manifold_learning=True requires categorical dimensions. "
                "Either cat_dims is empty or cat_cardinalities is not provided."
            )

        # Auto-compute embedding dimension if not provided
        if self.manifold_embedding_dim is None:
            self._computed_embedding_dim = compute_embedding_dim(
                self._cat_cardinalities, self.max_embedding_dim
            )
        else:
            self._computed_embedding_dim = self.manifold_embedding_dim

        # Build embedding network
        self.embedding_net = CategoricalEmbeddingNet(
            cat_cardinalities=self._cat_cardinalities,
            embedding_dim=self._computed_embedding_dim,
            embedding_type=self.embedding_type,
        )

        # Split X into continuous and categorical parts
        X_cont, X_cat = split_continuous_categorical(X, self._cat_dims)

        # One-hot encode categoricals
        X_one_hot = one_hot_encode_categoricals(X_cat, self._cat_cardinalities)

        # Embed via neural network
        with torch.no_grad():
            X_latent = self.embedding_net(X_one_hot)

        # Concatenate continuous and latent embeddings
        if X_cont.shape[1] > 0:
            X_combined = torch.cat([X_cont, X_latent], dim=1)
        else:
            X_combined = X_latent

        # Fit GP on combined space (no categorical dims, so use SingleTaskGP)
        self.model = SingleTaskGP(
            train_X=X_combined,
            train_Y=y,
            input_transform=Normalize(d=X_combined.shape[-1]),
            outcome_transform=Standardize(m=1),
        )

        mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
        fit_gpytorch_mll(mll)
        self._is_fitted = True

    def predict(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (mean, variance) of the GP posterior.

        Args:
            X: (m, d) test inputs.

        Returns:
            mean: (m,) predictive mean.
            variance: (m,) predictive variance.
        """
        if not self._is_fitted or self.model is None:
            raise RuntimeError("GPSurrogate must be fitted before calling predict().")

        self.model.eval()
        X = X.to(torch.float64)

        # Transform X if using manifold learning
        if self.use_manifold_learning:
            X_combined = self._transform_for_prediction(X)
        else:
            X_combined = X

        with torch.no_grad():
            posterior = self.model.posterior(X_combined)
            mean = posterior.mean.squeeze(-1)
            variance = posterior.variance.squeeze(-1)

        return mean, variance

    def _transform_for_prediction(self, X: torch.Tensor) -> torch.Tensor:
        """Transform test data using manifold embeddings.

        Args:
            X: (m, d) test inputs in original space.

        Returns:
            X_combined: (m, d_combined) in combined continuous + latent space.
        """
        if self.embedding_net is None:
            raise RuntimeError("Embedding network not initialized for manifold prediction.")

        # Split into continuous and categorical parts
        X_cont, X_cat = split_continuous_categorical(X, self._cat_dims)

        # One-hot encode categoricals
        X_one_hot = one_hot_encode_categoricals(X_cat, self._cat_cardinalities)

        # Embed via neural network
        X_latent = self.embedding_net(X_one_hot)

        # Concatenate continuous and latent embeddings
        if X_cont.shape[1] > 0:
            X_combined = torch.cat([X_cont, X_latent], dim=1)
        else:
            X_combined = X_latent

        return X_combined
