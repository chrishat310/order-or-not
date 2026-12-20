"""Upper Confidence Bound acquisition function."""

from __future__ import annotations

import math

import torch

from mvbo.surrogates.base import BaseSurrogate


class UpperConfidenceBound:
    """UCB acquisition: mean - beta * std (for minimisation).

    UCB(x) = mu(x) - beta * sigma(x)

    Lower values are better under minimisation, so we return the negative
    UCB so that the acquisition optimizer can maximise it consistently.

    Returns: -UCB = -(mu - beta * sigma) = -mu + beta * sigma
    """

    def __init__(self, beta: float = 2.0) -> None:
        """
        Args:
            beta: Exploration-exploitation trade-off. Larger beta = more exploration.
        """
        self.beta = beta

    def __call__(self, X: torch.Tensor, surrogate: BaseSurrogate) -> torch.Tensor:
        """Evaluate UCB at candidate points.

        Args:
            X: (m, d) candidate points.
            surrogate: Fitted surrogate model.

        Returns:
            (m,) acquisition values (higher = better candidate).
        """
        mean, variance = surrogate.predict(X)
        sigma = variance.clamp(min=0.0).sqrt()
        # Return negative UCB so optimizer can maximise (i.e. minimise objective)
        return -mean + self.beta * sigma
