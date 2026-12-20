"""Probability-of-best acquisition: exact p_best over the candidate set.

For a frozen TabPFN the predictive at each candidate is a per-query MARGINAL
bar distribution (no cross-candidate covariance). Under the induced product
joint, the probability that candidate i attains the LOWEST objective value in
the scored set is a single quadrature on the shared bar grid:

    p_best(i) = sum_k p_i(k) * prod_{j != i} S_j(k),
    S_j(k)    = P(y_j > bin k) + 0.5 * P(y_j in bin k)   (half-tie credit)

This is the p_min of Entropy Search (Hennig & Schuler 2012, JMLR), which a GP
can only approximate; the bar distribution makes it exact and vectorized. The
same product-of-CDFs object underlies the max-value law of MES (Wang & Jegelka
2017, ICML). Marginal Thompson sampling is one draw from this distribution;
p_best-greedy (this acquisition, argmax'd by AcquisitionOptimizer) is its mode.

NOTE: p_best is SET-RELATIVE -- it is only meaningful because the optimizer
evaluates the whole candidate batch in one call (see optimizer.py: a single
`acquisition_fn(candidates, surrogate)` over all n_candidates). Do not use with
a chunked/streaming evaluator. See docs/prereg_pbest_selection.md.
"""

from __future__ import annotations

import torch

from mvbo.surrogates.base import BaseSurrogate

_LOG_EPS = 1e-30


def pbest_from_bar(dist: object) -> torch.Tensor:
    """Exact p_best over the candidate set from a TabPFN bar distribution.

    Args:
        dist: FullOutputDict with "criterion" (borders) and "logits" (m, n_bins).

    Returns:
        (m,) probability each candidate is the set's minimum (higher = better).
    """
    try:
        logits = dist["logits"]  # (m, n_bins)
        _ = dist["criterion"].borders  # shared grid; presence check only
    except (KeyError, TypeError) as e:
        raise AttributeError(
            f"Unexpected bar distribution format. "
            f"Expected a dict with 'criterion' and 'logits' keys. Error: {e}"
        ) from e

    probs = torch.softmax(logits.double(), dim=-1)          # (m, K)
    cdf = probs.cumsum(dim=-1)                              # F_j(k) = P(y_j <= k)
    surv = (1.0 - cdf + 0.5 * probs).clamp_(0.0, 1.0)       # S_j(k), half-tie
    log_s = torch.log(surv.clamp(min=_LOG_EPS))             # (m, K)
    # prod over j != i in log space: total minus own contribution
    log_prod_excl = log_s.sum(dim=0, keepdim=True) - log_s  # (m, K)
    return (probs * torch.exp(log_prod_excl)).sum(dim=-1)   # (m,)


class ProbabilityOfBest:
    """p_best acquisition (higher = better; already maximizer-aligned).

    Bar-distribution surrogates get the exact quadrature; surrogates exposing
    only Gaussian marginals (GP fallback) get a Monte-Carlo estimate from
    independent marginal draws (same product-joint semantics).
    """

    def __init__(self, n_mc: int = 512, seed: int | None = None) -> None:
        self.n_mc = n_mc
        self.seed = seed

    def __call__(self, X: torch.Tensor, surrogate: BaseSurrogate) -> torch.Tensor:
        dist = surrogate.predict_distribution(X)
        if dist is not None:
            return pbest_from_bar(dist)

        mean, variance = surrogate.predict(X)
        sigma = variance.clamp(min=0.0).sqrt()
        gen = None
        if self.seed is not None:
            gen = torch.Generator(device=mean.device).manual_seed(self.seed)
        noise = torch.randn(self.n_mc, mean.shape[0], generator=gen,
                            dtype=mean.dtype, device=mean.device)
        draws = mean.unsqueeze(0) + sigma.unsqueeze(0) * noise  # (n_mc, m)
        wins = torch.bincount(draws.argmin(dim=1), minlength=mean.shape[0])
        return wins.to(mean.dtype) / float(self.n_mc)
