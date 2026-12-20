"""Apply a CDF warp to a TabPFN/PFNs4BO bar predictive.

A bar predictive is the triple ``(borders, probs, widths)`` where ``borders``
is a length-``N+1`` vector of bin edges and ``probs`` is a length-``N`` vector
of bin masses summing to one. Its CDF is piecewise-linear in ``y`` and
piecewise-constant in density.

To recalibrate, we keep the bins fixed (support invariant) and recompute
``probs`` so that the cumulative distribution matches ``g(F_old)`` at every
border. This is the unique transform with the property
``PIT_new(y) = g(PIT_old(y))`` for all ``y`` in support, up to
bin-discretisation error.
"""

from __future__ import annotations

from typing import Callable

import torch


def apply_cdf_warp_to_bar(
    borders: torch.Tensor,
    probs: torch.Tensor,
    warp_fn: Callable[[float | torch.Tensor], float | torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Remap a bar predictive's per-bin probabilities via a CDF warp.

    Args:
        borders: ``(N+1,)`` float tensor of bin edges, strictly increasing.
        probs: ``(N,)`` float tensor of bin probabilities. Must sum to 1
            (small numerical error is tolerated and renormalised at the end).
        warp_fn: a callable ``g: [0, 1] → [0, 1]``, applied pointwise. Must
            be monotone non-decreasing. Endpoints are enforced afterwards.

    Returns:
        ``(borders, new_probs)``. Borders are returned unchanged. ``new_probs``
        is float64, non-negative, sums to 1 (within float tolerance), and
        encodes a valid CDF via cumulative sum.
    """
    if probs.ndim != 1:
        raise ValueError(f"probs must be 1D; got shape {tuple(probs.shape)}")
    if borders.ndim != 1 or borders.shape[0] != probs.shape[0] + 1:
        raise ValueError(
            f"borders must have length probs.shape[0]+1 = {probs.shape[0] + 1}; "
            f"got {borders.shape[0]}"
        )

    probs64 = probs.to(torch.float64)
    cdf_old = torch.zeros(probs.shape[0] + 1, dtype=torch.float64)
    cdf_old[1:] = torch.cumsum(probs64, dim=0)
    cdf_old = cdf_old.clamp(0.0, 1.0)

    # Apply warp pointwise. We tolerate either a tensor-aware or a
    # scalar-only callable.
    try:
        cdf_new = warp_fn(cdf_old)
        cdf_new = torch.as_tensor(cdf_new, dtype=torch.float64)
        if cdf_new.shape != cdf_old.shape:
            raise ValueError("warp_fn did not return a same-shape tensor")
    except (TypeError, RuntimeError, ValueError):
        cdf_new = torch.tensor(
            [float(warp_fn(float(c))) for c in cdf_old.tolist()],
            dtype=torch.float64,
        )

    # Endpoint correction: a numerically-clipped warp may produce
    # g(0) ≠ 0 or g(1) ≠ 1. Force endpoints.
    cdf_new[0] = 0.0
    cdf_new[-1] = 1.0

    # Monotonicity guard. cummax enforces non-decreasing without
    # discarding the warp's interior shape (only touches strict drops).
    cdf_new = torch.cummax(cdf_new, dim=0).values

    new_probs = (cdf_new[1:] - cdf_new[:-1]).clamp(min=0.0)

    total = new_probs.sum()
    if total > 0:
        new_probs = new_probs / total

    return borders, new_probs
