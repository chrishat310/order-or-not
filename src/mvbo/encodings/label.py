"""Label / ordinal encoding for categorical variables."""

from __future__ import annotations

import torch


class LabelEncoder:
    """Passes categorical columns through as integer indices (no expansion).

    This is the simplest encoding: category k stays as the scalar k. Suitable
    for tree-based models and TabPFN, which handle integer categoricals natively.
    Continuous/integer columns are passed through unchanged.
    """

    def __init__(self) -> None:
        self._cat_dims: list[int] = []
        self._is_fitted: bool = False

    def fit(self, cat_dims: list[int], cat_cardinalities: list[int] | None = None) -> None:
        """Store categorical column indices.

        Args:
            cat_dims: Column indices of categorical variables.
            cat_cardinalities: Unused, kept for interface consistency.
        """
        self._cat_dims = cat_dims
        self._is_fitted = True

    def transform(self, X: torch.Tensor) -> torch.Tensor:
        """Cast categorical columns to integer (long) dtype, rest unchanged.

        Args:
            X: (n, d) input tensor.

        Returns:
            (n, d) tensor; categorical dims are rounded to nearest int.
        """
        if not self._is_fitted:
            raise RuntimeError("LabelEncoder must be fitted before transform().")
        X = X.clone()
        for col in self._cat_dims:
            X[:, col] = X[:, col].round()
        return X

    def fit_transform(
        self,
        X: torch.Tensor,
        cat_dims: list[int],
        cat_cardinalities: list[int] | None = None,
    ) -> torch.Tensor:
        self.fit(cat_dims, cat_cardinalities)
        return self.transform(X)
