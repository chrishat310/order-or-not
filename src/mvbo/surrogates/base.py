"""Abstract surrogate model interface for mixed-variable Bayesian optimization."""

from abc import ABC, abstractmethod

import torch


class BaseSurrogate(ABC):
    """Abstract surrogate model for mixed-variable BO.

    All surrogates must implement fit() and predict(). Surrogates that output
    a full predictive distribution (e.g., TabPFN bar distribution) can also
    override predict_distribution() to enable Thompson Sampling and exact EI.
    """

    @abstractmethod
    def fit(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        cat_dims: list[int] | None = None,
        cat_cardinalities: list[int] | None = None,
        int_dims: list[int] | None = None,
        int_cardinalities: list[int] | None = None,
    ) -> None:
        """Fit surrogate to observations.

        Args:
            X: Training inputs of shape (n, d).
            y: Training targets of shape (n,) or (n, 1).
            cat_dims: Indices of categorical columns in X.
            cat_cardinalities: Number of categories for each categorical dim.
            int_dims: Indices of integer-typed columns in X. Most surrogates
                ignore this (integer dims are handled as continuous via
                rounding).
            int_cardinalities: Discrete cardinality per integer dim
                (``int(high) - int(low) + 1``); same length as ``int_dims``.
        """
        pass

    @abstractmethod
    def predict(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (mean, variance) predictions.

        Args:
            X: Test inputs of shape (m, d).

        Returns:
            mean: Predictive mean of shape (m,).
            variance: Predictive variance of shape (m,).
        """
        pass

    def predict_distribution(self, X: torch.Tensor) -> object | None:
        """Return full predictive distribution for surrogates that support it.

        For surrogates outputting a bar distribution (e.g., TabPFN), this
        returns the full distribution object enabling exact EI computation
        and Thompson Sampling without Gaussian assumptions.

        Args:
            X: Test inputs of shape (m, d).

        Returns:
            Full predictive distribution, or None for GP-based surrogates.
        """
        return None

    def is_fitted(self) -> bool:
        """Return whether the surrogate has been fitted to data."""
        return getattr(self, "_is_fitted", False)

    def supports_analytic_acq_gradients(self) -> bool:
        """Whether acquisition gradients w.r.t. X are available via autograd.

        Surrogates can override this to opt into gradient-based acquisition
        optimization in mixed-variable settings.
        """
        return False
