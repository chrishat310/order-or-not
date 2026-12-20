"""GP+ style manifold learning for categorical variables via neural network embeddings."""

from __future__ import annotations

import torch
import torch.nn as nn


def compute_embedding_dim(
    cat_cardinalities: list[int], max_dim: int = 10
) -> int:
    """Auto-compute embedding dimension from categorical cardinalities.

    Each categorical with k levels can have at most k-1 dimensional latent space.
    We use the maximum cardinality minus 1, bounded by max_dim.

    Args:
        cat_cardinalities: Number of categories per categorical dimension.
        max_dim: Maximum embedding dimension (upper bound).

    Returns:
        Computed embedding dimension.

    Example:
        >>> compute_embedding_dim([3, 4, 5])
        4
        >>> compute_embedding_dim([2, 2, 2])
        1
    """
    if not cat_cardinalities:
        return 0
    return min(max(cat_cardinalities) - 1, max_dim)


def split_continuous_categorical(
    X: torch.Tensor, cat_dims: list[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split tensor into continuous and categorical parts.

    Args:
        X: (n, d) tensor with mixed continuous and categorical columns.
        cat_dims: Indices of categorical columns.

    Returns:
        (X_cont, X_cat): Continuous and categorical parts.
            - X_cont: (n, n_cont) tensor of continuous columns
            - X_cat: (n, n_cat) tensor of categorical columns (as integers)
    """
    n, d = X.shape
    cont_dims = [i for i in range(d) if i not in cat_dims]

    X_cont = X[:, cont_dims] if cont_dims else torch.empty(n, 0, dtype=X.dtype)
    X_cat = X[:, cat_dims]

    return X_cont, X_cat


def one_hot_encode_categoricals(
    X_cat: torch.Tensor, cat_cardinalities: list[int]
) -> torch.Tensor:
    """One-hot encode categorical variables.

    Args:
        X_cat: (n, n_cat) tensor of categorical values (0-indexed integers).
        cat_cardinalities: Number of categories per dimension.

    Returns:
        (n, sum(cardinalities)) one-hot encoded tensor.
    """
    n = X_cat.shape[0]
    parts = []

    for col_idx, n_cats in enumerate(cat_cardinalities):
        indices = X_cat[:, col_idx].long().clamp(0, n_cats - 1)
        one_hot = torch.zeros(n, n_cats, dtype=X_cat.dtype, device=X_cat.device)
        one_hot.scatter_(1, indices.unsqueeze(1), 1.0)
        parts.append(one_hot)

    return torch.cat(parts, dim=1)


class CategoricalEmbeddingNet(nn.Module):
    """Neural network for embedding categorical variables into latent space.

    Supports two embedding types:
    - deterministic: Each categorical maps to fixed embedding (lookup table)
    - probabilistic: Each categorical maps to mean + log_var for VAE-style sampling
    """

    def __init__(
        self,
        cat_cardinalities: list[int],
        embedding_dim: int,
        embedding_type: str = "deterministic",
    ) -> None:
        """Initialize embedding network.

        Args:
            cat_cardinalities: Number of categories per dimension.
            embedding_dim: Dimension of learned embeddings.
            embedding_type: "deterministic" or "probabilistic".
        """
        super().__init__()

        if embedding_type not in ["deterministic", "probabilistic"]:
            raise ValueError(
                f"embedding_type must be 'deterministic' or 'probabilistic', "
                f"got {embedding_type!r}"
            )

        self.cat_cardinalities = cat_cardinalities
        self.embedding_dim = embedding_dim
        self.embedding_type = embedding_type

        # Create independent embedding/linear layers for each categorical variable
        self.embedding_layers = nn.ModuleList()

        for n_cats in cat_cardinalities:
            if embedding_type == "deterministic":
                # Lookup table: input is one-hot, output is embedding
                # We'll apply via linear transformation of one-hot
                layer = nn.Linear(n_cats, embedding_dim, bias=False)
            else:  # probabilistic
                # VAE-style: output mean and log_var for sampling
                layer = nn.Linear(n_cats, 2 * embedding_dim, bias=False)

            # Initialize with float64 to match GP data
            layer.to(torch.float64)
            self.embedding_layers.append(layer)

    def forward(self, X_one_hot: torch.Tensor) -> torch.Tensor:
        """Embed one-hot categorical variables.

        Args:
            X_one_hot: (n, sum(cardinalities)) one-hot encoded tensor.

        Returns:
            Embeddings: (n, n_cat * embedding_dim) for deterministic,
                       or (n, n_cat * embedding_dim) for probabilistic (after sampling).
        """
        embeddings = []
        col_idx = 0

        for layer, n_cats in zip(self.embedding_layers, self.cat_cardinalities):
            # Extract one-hot for this categorical
            X_one_hot_i = X_one_hot[:, col_idx : col_idx + n_cats]

            if self.embedding_type == "deterministic":
                # Direct embedding projection
                embed_i = layer(X_one_hot_i)
            else:  # probabilistic
                # Project to mean + log_var, then sample
                output = layer(X_one_hot_i)
                mean = output[:, : self.embedding_dim]
                log_var = output[:, self.embedding_dim :]

                # Sample from N(mean, exp(log_var))
                epsilon = torch.randn_like(mean)
                embed_i = mean + torch.exp(0.5 * log_var) * epsilon

            embeddings.append(embed_i)
            col_idx += n_cats

        # Concatenate all embeddings
        return torch.cat(embeddings, dim=1)
