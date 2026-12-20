"""One-hot encoding for categorical variables."""

from __future__ import annotations

import torch


class OneHotEncoder:
    """Encodes categorical columns as one-hot vectors.

    Continuous and integer columns are passed through unchanged. Each
    categorical column of cardinality k is replaced by k binary columns.

    Example:
        X = [[1.0, 0],   # col 0 continuous, col 1 categorical (3 cats)
             [2.0, 2]]
        encoder.fit_transform(X, cat_dims=[1], cat_cardinalities=[3])
        # -> [[1.0, 1, 0, 0],
        #     [2.0, 0, 0, 1]]
    """

    def __init__(self) -> None:
        self._cat_dims: list[int] = []
        self._cat_cardinalities: list[int] = []
        self._is_fitted: bool = False

    def fit(self, cat_dims: list[int], cat_cardinalities: list[int]) -> None:
        """Store encoding parameters.

        Args:
            cat_dims: Column indices that are categorical in the original X.
            cat_cardinalities: Number of categories for each categorical dim.
        """
        if len(cat_dims) != len(cat_cardinalities):
            raise ValueError("cat_dims and cat_cardinalities must have the same length.")
        self._cat_dims = cat_dims
        self._cat_cardinalities = cat_cardinalities
        self._is_fitted = True

    def transform(self, X: torch.Tensor) -> torch.Tensor:
        """Apply one-hot encoding.

        Args:
            X: (n, d) tensor with categorical columns as integer indices.

        Returns:
            (n, d') tensor where each categorical col is replaced by k binary cols.
        """
        if not self._is_fitted:
            raise RuntimeError("OneHotEncoder must be fitted before transform().")

        n, d = X.shape
        continuous_cols = [i for i in range(d) if i not in self._cat_dims]

        parts: list[torch.Tensor] = []
        # Keep a running pointer into the original columns
        for col_idx in sorted(continuous_cols):
            parts.append(X[:, col_idx : col_idx + 1])

        for cat_idx, n_cats in zip(self._cat_dims, self._cat_cardinalities):
            indices = X[:, cat_idx].long().clamp(0, n_cats - 1)
            one_hot = torch.zeros(n, n_cats, dtype=X.dtype)
            one_hot.scatter_(1, indices.unsqueeze(1), 1.0)
            parts.append(one_hot)

        return torch.cat(parts, dim=1)

    def fit_transform(
        self,
        X: torch.Tensor,
        cat_dims: list[int],
        cat_cardinalities: list[int],
    ) -> torch.Tensor:
        self.fit(cat_dims, cat_cardinalities)
        return self.transform(X)

    @property
    def output_dim(self) -> int | None:
        """Total output dimension after encoding (requires knowing input dim)."""
        return None  # depends on original d; compute externally if needed
