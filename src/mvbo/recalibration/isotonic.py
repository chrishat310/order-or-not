"""Offline isotonic CDF-warp recalibrator.

Fits a monotone non-decreasing function ``g: [0, 1] → [0, 1]`` such that
``g(PIT_t)`` evaluated on the calibration history matches a uniform
distribution. The fit is the empirical CDF of the PIT history; we wrap
that in ``sklearn.isotonic.IsotonicRegression`` to get a smoothed,
interpolatable callable.

Anchor: Deshpande & Kuleshov, "Online Calibration of Deep Learning Models
for Sequential Decision-Making", AISTATS 2024 (arXiv:2112.04620).
Standard recipe — apply at every BO iter, refit the warp on the
accumulated PIT history, transform the next iter's predictive.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch


class IsotonicRecalibrator:
    """Offline isotonic CDF-warp fit on the BO trajectory's PIT history.

    Per BO iter, the loop calls :meth:`update` with the full PIT history
    so far; the recalibrator refits its warp; the next predictive is
    transformed via :meth:`warp_cdf` (directly, or through
    :meth:`apply_to_bar` for TabPFN's bar predictive).

    Before the first :meth:`update`, :meth:`warp_cdf` is the identity —
    the recalibrator is a no-op until enough history has accumulated.
    """

    def __init__(self, min_history: int = 5) -> None:
        """Args:
        min_history: minimum number of PIT observations before refitting.
            Below this, the recalibrator is identity. Default 5 is enough
            to defeat single-sample noise without requiring a long warm-up.
        """
        self._iso = None  # set on first update with sufficient history
        self.min_history = int(min_history)
        self._n_seen = 0

    def update(self, pit_history: Sequence[float]) -> None:
        pits = np.asarray(list(pit_history), dtype=np.float64)
        # Drop NaN/Inf — these come from out-of-support truths and
        # shouldn't influence the calibration warp.
        pits = pits[np.isfinite(pits)]
        pits = pits.clip(0.0, 1.0)
        self._n_seen = pits.size

        if self._n_seen < self.min_history:
            self._iso = None
            return

        # Empirical CDF: sort PITs, target each sorted PIT at its
        # rank-quantile i/n. Isotonic regression then gives a smoothed
        # monotone function that maps PIT_old → empirical-CDF-of-PITs.
        # A uniform-PIT history would map identity; biased PITs get
        # corrected by mapping their empirical CDF to the uniform target.
        from sklearn.isotonic import IsotonicRegression

        sorted_pits = np.sort(pits)
        n = sorted_pits.size
        # i/n for i = 1..n; this is the empirical CDF at each sorted PIT
        targets = (np.arange(1, n + 1, dtype=np.float64) - 0.5) / n
        # mid-rank (Hazen plotting position) avoids the bias toward 1
        # introduced by i/n; standard choice in empirical-CDF estimation.

        self._iso = IsotonicRegression(
            y_min=0.0, y_max=1.0, out_of_bounds="clip", increasing=True
        ).fit(sorted_pits, targets)

    def warp_cdf(self, p):
        if self._iso is None:
            return p
        arr = np.atleast_1d(np.asarray(p, dtype=np.float64)).clip(0.0, 1.0)
        warped = self._iso.predict(arr)
        # Endpoint correction: isotonic with clip may produce small
        # non-zero/one values at exact boundaries.
        warped = np.where(arr <= 0.0, 0.0, warped)
        warped = np.where(arr >= 1.0, 1.0, warped)
        warped = warped.clip(0.0, 1.0)
        if isinstance(p, torch.Tensor):
            return torch.as_tensor(warped, dtype=p.dtype).reshape(p.shape)
        if np.isscalar(p) or (hasattr(p, "ndim") and p.ndim == 0):
            return float(warped[0])
        return warped

    def apply_to_bar(self, borders, probs):
        from mvbo.recalibration.bar_predictive_wrap import apply_cdf_warp_to_bar

        return apply_cdf_warp_to_bar(borders, probs, self.warp_cdf)
