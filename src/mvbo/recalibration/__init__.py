"""Post-hoc online recalibration for BO surrogates.

Direction D-Tier-1: apply a learnt CDF-warp to a surrogate's predictive on
each BO iter, using the trajectory's own PIT history as the calibration
signal. The surrogate stays frozen; the warp is computed from the BO loop
and applied at acquisition time.

Two recalibrators:

  * ``IsotonicRecalibrator``  — offline isotonic regression on PIT history
    (Deshpande & Kuleshov 2024 style). Fits a monotone CDF warp such that
    warped PITs are uniform over the calibration history.
  * ``ACIRecalibrator``       — online scalar bias correction tracking PIT
    mean drift (Gibbs--Candès 2021 adaptive coverage). Targets *trajectory
    drift* in the PIT, which the trajectory-triple finding (CRPS quad,
    2026-05-19) identified as the load-bearing failure mode.

Both share the ``Recalibrator`` interface in :mod:`mvbo.recalibration.base`.
The CDF warp is applied to TabPFN's bar predictive via
:func:`mvbo.recalibration.bar_predictive_wrap.apply_cdf_warp_to_bar`,
preserving the bar's support and bin structure while remapping its
per-bin probabilities.
"""

from mvbo.recalibration.aci import ACIRecalibrator
from mvbo.recalibration.bar_predictive_wrap import apply_cdf_warp_to_bar
from mvbo.recalibration.base import Recalibrator
from mvbo.recalibration.isotonic import IsotonicRecalibrator

__all__ = [
    "Recalibrator",
    "IsotonicRecalibrator",
    "ACIRecalibrator",
    "apply_cdf_warp_to_bar",
]
