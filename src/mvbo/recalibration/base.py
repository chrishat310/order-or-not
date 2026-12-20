"""Recalibrator ABC + shared bar-predictive application path."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import torch


class Recalibrator(ABC):
    """Online post-hoc CDF recalibrator for BO surrogates.

    Subclasses implement two things:

      * :meth:`update` consumes the BO loop's PIT history (the sequence of
        ``F_t(y_t)`` values where ``F_t`` is the iter-``t`` surrogate
        predictive CDF and ``y_t`` is the observed truth at the proposed
        x). It returns nothing — internal state captures the fitted warp.
      * :meth:`warp_cdf` evaluates the fitted CDF warp ``g: [0, 1] → [0, 1]``
        at a point or batch. The warp must be (a) monotone non-decreasing
        and (b) map endpoints to endpoints (``g(0) = 0``, ``g(1) = 1``).

    The default :meth:`apply_to_bar` uses :meth:`warp_cdf` to remap a bar
    predictive's per-bin probabilities while keeping bin borders fixed.
    """

    @abstractmethod
    def update(self, pit_history: Sequence[float]) -> None:
        """Re-fit / step the recalibrator using observed PITs.

        Args:
            pit_history: PIT values produced by the (uncalibrated)
                surrogate at every prior BO iter where a truth has been
                observed. Empty sequences are a no-op.
        """

    @abstractmethod
    def warp_cdf(self, p: float | torch.Tensor) -> float | torch.Tensor:
        """Evaluate the fitted CDF warp.

        Args:
            p: scalar in ``[0, 1]`` or a tensor of such scalars.

        Returns:
            Warped value(s), same shape as ``p``. Output is in ``[0, 1]``,
            monotone in ``p``. Before the first :meth:`update`, returns
            ``p`` unchanged (identity warp).
        """

    def apply_to_bar(
        self,
        borders: torch.Tensor,
        probs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the fitted CDF warp to a bar predictive.

        Args:
            borders: ``(N+1,)`` float64 tensor of bin edges.
            probs: ``(N,)`` float64 tensor of bin probabilities (sums to 1).

        Returns:
            ``(borders, new_probs)`` — borders are unchanged; new_probs is
            the per-bin probability of the warped CDF. The recalibrated
            predictive shares the original's support and bin structure.

        The transform is exact: by construction the PIT of any truth ``y``
        under the new bar predictive equals ``warp_cdf(F_old(y))`` up to
        bin-discretisation error.
        """
        from mvbo.recalibration.bar_predictive_wrap import apply_cdf_warp_to_bar

        return apply_cdf_warp_to_bar(borders, probs, self.warp_cdf)
