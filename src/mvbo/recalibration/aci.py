"""Online scalar ACI (Gibbs--Candès 2021) recalibrator.

Targets *trajectory drift* in the PIT (the 2026-05-19 finding that
TabPFN-v3's |PIT − 0.5| grows late-iter on engineering even as NLL/CRPS
improve). Rather than fitting a flexible warp like isotonic, ACI tracks
a single scalar bias ``alpha_t`` and corrects:

    g_t(p) = clip(p + alpha_t, 0, 1)

with the online update (stochastic approximation form)

    alpha_{t+1} = (1 - gamma) * alpha_t + gamma * (0.5 - PIT_t)

Equivalent to ``alpha_t + gamma * (0.5 - g_t(PIT_t))``: at each step,
nudge ``alpha`` toward the value that would centre the *warped* PIT at
0.5. The EWMA decay ``(1 - gamma)`` is what makes the update converge —
without it, ``alpha`` drifts indefinitely.

Fixed point: ``alpha* = 0.5 - E[PIT]``. So if the surrogate's
uncalibrated PIT history has mean 0.65, ``alpha`` converges to -0.15
and the warp pulls warped PITs to centre at 0.5.

Anchor: Gibbs & Candès, "Adaptive Conformal Inference Under Distribution
Shift", NeurIPS 2021. Default ``gamma=0.05`` per their recommendation;
no per-problem tuning — gamma is a methodological commitment, not a
hyperparameter to sweep.

This is a deliberately minimal ACI variant. The full Gibbs-Candès
algorithm targets a coverage parameter ``alpha`` (miscoverage rate) for
prediction intervals; here we re-purpose the same EWMA-step machinery
to drive PIT mean to 0.5. The two are equivalent up to a re-
parameterisation of the corrected CDF.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch


class ACIRecalibrator:
    """Online scalar bias-correction recalibrator with Gibbs-Candès update."""

    def __init__(self, gamma: float = 0.05, alpha0: float = 0.0,
                 alpha_clip: float = 0.5, min_history: int = 1) -> None:
        """Args:
        gamma: step size for the online update. Gibbs-Candès recommend
            0.05; smaller values give slower adaptation but lower
            variance. Methodological commitment — don't sweep.
        alpha0: initial bias correction (identity warp = 0.0).
        alpha_clip: maximum magnitude of |alpha|. Prevents the warp from
            saturating to the boundary on a pathological PIT stream.
        min_history: PIT history length below which the recalibrator
            stays identity. Default 1 — ACI starts adapting from the
            first observation.
        """
        self.gamma = float(gamma)
        self.alpha = float(alpha0)
        self.alpha_clip = float(alpha_clip)
        self.min_history = int(min_history)
        self._n_processed = 0
        self._history_trace: list[float] = []  # alpha values over time

    def update(self, pit_history: Sequence[float]) -> None:
        pits = np.asarray(list(pit_history), dtype=np.float64)
        pits = pits[np.isfinite(pits)]
        pits = pits.clip(0.0, 1.0)

        # Only process PIT observations we haven't seen yet.
        new = pits[self._n_processed:]
        one_minus_gamma = 1.0 - self.gamma
        for pit in new:
            # EWMA update with fixed point at alpha* = 0.5 - E[pit].
            self.alpha = one_minus_gamma * self.alpha + self.gamma * (0.5 - float(pit))
            if self.alpha > self.alpha_clip:
                self.alpha = self.alpha_clip
            elif self.alpha < -self.alpha_clip:
                self.alpha = -self.alpha_clip
            self._history_trace.append(self.alpha)
        self._n_processed = int(pits.size)

    def warp_cdf(self, p):
        if self._n_processed < self.min_history:
            return p
        if isinstance(p, torch.Tensor):
            return (p + self.alpha).clamp(0.0, 1.0)
        arr = np.asarray(p, dtype=np.float64) + self.alpha
        arr = np.clip(arr, 0.0, 1.0)
        if np.isscalar(p) or (hasattr(p, "ndim") and p.ndim == 0):
            return float(arr)
        return arr

    def apply_to_bar(self, borders, probs):
        from mvbo.recalibration.bar_predictive_wrap import apply_cdf_warp_to_bar

        return apply_cdf_warp_to_bar(borders, probs, self.warp_cdf)
