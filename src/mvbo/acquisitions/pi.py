"""Probability of Improvement acquisition function.

This is the in-class control for the quantile-invariance argument: PI at the incumbent
reports ``F(y_best | x)``, a level-set functional of the predictive CDF, so a
recalibration map that is monotone and applied uniformly over the candidate
set relabels quantile levels without reordering candidates. Expected
Improvement is outside that class — it integrates the distribution function
below the incumbent, and two candidates whose CDFs cross can exchange
places under such a map.

Bar-predictive-exact only. No Gaussian fallback (see ``ProbabilityOfImprovement``
docstring for why).
"""

from __future__ import annotations

import torch


def bar_distribution_pi(
    dist: object,
    y_best: float,
    recalibrator: object | None = None,
) -> torch.Tensor:
    """Exact probability of improvement from a TabPFN bar distribution.

    Convention: minimisation, higher PI = better. PI(x) = F(y_best | x), the
    predictive CDF evaluated at the incumbent — exact under the bar
    predictive (no Gaussian approximation), with within-bin density treated
    as uniform so the readout is linearly interpolated for a threshold that
    falls *inside* a bin. This is bit-for-bit the same expression as
    ``_bar_pit`` (``src/mvbo/utils/calibration.py:193-199``), which is what
    ``test_pi_acquisition.py`` Test A pins.

    Because the readout is exact at bin borders and only linearly
    interpolated inside a bin, exact quantile-level invariance under a
    monotone recalibration warp holds at bin borders and up to that
    interpolation error inside a bin — see ``test_pi_acquisition.py`` Test D
    for the honestly-scoped version of that claim, and Test C for the
    documented case where the interpolation error lets two candidates swap
    order under a nonlinear warp.

    The two-shape unpack and the recalibration block below are copied
    VERBATIM from ``bar_distribution_ei`` (``src/mvbo/acquisitions/ei.py``)
    deliberately, not refactored into a shared helper — ``bar_distribution_ei``
    is on the live path of T9, T12, T13-T17, B', B'' and M, and this
    deliverable must not touch it. This block is the whole point of the PI
    deliverable: if the warp does not arrive here, the campaign returns a
    perfect null for the wrong reason.

    Args:
        dist: TabPFN bar distribution object. Either a dict with
            "criterion" (bearing .borders) and "logits" keys (the vendored
            v2-fork shape), or an object exposing .borders and
            .probabilities directly (the pip-v3 shape this campaign runs).
        y_best: Best observed objective value so far (assuming minimisation).
        recalibrator: optional ``mvbo.recalibration.Recalibrator``. When
            provided, the bar distribution's per-bin probabilities are
            remapped via the recalibrator's fitted CDF warp before PI is
            computed. Bin borders are unchanged.

    Returns:
        (m,) PI values.
    """
    # --- BEGIN verbatim copy of the two-shape unpack, ei.py:125-147 ---
    if isinstance(dist, dict):
        # dist is a FullOutputDict (plain dict) with keys "criterion" and "logits".
        # criterion is a FullSupportBarDistribution; logits are (m, n_bins) log-probabilities.
        try:
            borders = dist["criterion"].borders  # (n_bins + 1,)
            logits = dist["logits"]  # (m, n_bins) — already log-probabilities
            probs = torch.softmax(logits, dim=-1).to(torch.float64)  # (m, n_bins)
        except (KeyError, TypeError) as e:
            raise AttributeError(
                f"Unexpected bar distribution format from TabPFN. "
                f"Expected a dict with 'criterion' and 'logits' keys. Error: {e}"
            ) from e
    elif hasattr(dist, "borders") and hasattr(dist, "probabilities"):
        borders = dist.borders
        probs = torch.as_tensor(dist.probabilities, dtype=torch.float64)
    else:
        raise AttributeError(
            "Unexpected bar distribution format. Expected a TabPFN dict or a "
            "botorch_community BoundedRiemannPosterior-like object."
        )

    if probs.ndim == 3 and probs.shape[0] == 1:
        probs = probs.squeeze(0)
    # --- END verbatim copy of the two-shape unpack ---

    # --- BEGIN verbatim copy of the recalibration block, ei.py:152-172 ---
    # Direction-D Tier-1 recalibration: remap per-bin probabilities via the
    # fitted CDF warp. Borders are unchanged (the bar predictive's support is
    # preserved). The recalibrator is applied per test-point row.
    if recalibrator is not None:
        from mvbo.recalibration.bar_predictive_wrap import apply_cdf_warp_to_bar

        # The warp runs through numpy (sklearn isotonic / scalar ACI) and returns CPU
        # tensors, while pip tabpfn>=8 keeps logits and borders on the model device.
        # Warp on CPU, then put probs back on the device the borders live on so the
        # PI product below is single-device (this raised "Expected all tensors to be
        # on the same device" on the 2026-09-07 ORCD gate; the vendored v2 fork
        # returned CPU tensors, which is why the May runs never saw it).
        probs_device = probs.device
        borders_t = torch.as_tensor(borders, dtype=torch.float64).detach().cpu()
        probs_cpu = probs.detach().cpu()
        if probs_cpu.ndim == 2:
            new_rows = []
            for row in probs_cpu:
                _, recal_row = apply_cdf_warp_to_bar(borders_t, row, recalibrator.warp_cdf)
                new_rows.append(recal_row)
            probs = torch.stack(new_rows, dim=0).to(probs_device)
        else:
            _, probs = apply_cdf_warp_to_bar(borders_t, probs_cpu, recalibrator.warp_cdf)
            probs = probs.to(probs_device)
    # --- END verbatim copy of the recalibration block ---

    # PI readout: F(y_best | x), the predictive CDF at the incumbent. Within-bin
    # density is uniform, so the CDF is linear inside a bin — mirrors EI's device
    # handling (build y_t on lower.device, as ei.py:189-191 does).
    lower = torch.as_tensor(borders[:-1], dtype=torch.float64)
    upper = torch.as_tensor(borders[1:], dtype=torch.float64)
    width = (upper - lower).clamp(min=1e-12)
    y_t = torch.as_tensor(y_best, dtype=torch.float64, device=lower.device)
    contrib = ((y_t - lower) / width).clamp(min=0.0, max=1.0)
    pi = (probs * contrib.unsqueeze(0)).sum(dim=-1)  # (m,)
    return pi


class ProbabilityOfImprovement:
    """Probability of Improvement acquisition function.

    Bar-predictive-exact only. Convention: minimisation, higher PI = better.

    Two deliberate differences from ``ExpectedImprovement``:

    - No ``use_bar_distribution`` flag. ``bo.use_bar_ei`` is read only inside
      the ``ei`` and ``cei`` branches of the BO loop's acquisition dispatch
      and means nothing on this path. PI uses the bar predictive
      unconditionally.
    - No Gaussian fallback. If ``surrogate.predict_distribution(X)`` returns
      ``None``, this raises ``NotImplementedError`` rather than falling back
      to a Gaussian PI. A Gaussian PI is still inside the invariant class
      mathematically, but a *silent* fallback would mean an arm that quietly
      stopped using the bar predictive while still being reported as the
      in-class control — so the run must die loudly instead of producing a
      null for the wrong reason. On the tabpfn backend this never fires.
    """

    def __init__(self, y_best: float, recalibrator: object | None = None) -> None:
        """
        Args:
            y_best: Best observed objective value so far (assuming minimisation).
            recalibrator: optional ``mvbo.recalibration.Recalibrator``. When
                provided, the predictive CDF is recalibrated via the fitted
                warp before PI is computed (bar predictive via
                ``bar_distribution_pi``).
        """
        self.y_best = y_best
        self.recalibrator = recalibrator

    def __call__(self, X: torch.Tensor, surrogate) -> torch.Tensor:
        """Evaluate PI at candidate points X.

        Args:
            X: (m, d) candidate points.
            surrogate: Fitted BaseSurrogate instance.

        Returns:
            (m,) PI values.

        Raises:
            NotImplementedError: if the surrogate does not provide a bar
                predictive distribution. See the class docstring: this is a
                deliberate loud failure, not a fallback.
        """
        dist = surrogate.predict_distribution(X)
        if dist is None:
            raise NotImplementedError(
                "ProbabilityOfImprovement requires a bar predictive distribution "
                "(surrogate.predict_distribution(X) returned None). A Gaussian PI "
                "would still be inside the invariant class of prop:c3-quantile, "
                "but this acquisition does not implement a silent fallback: an "
                "arm that quietly stopped using the bar predictive while still "
                "being reported as the in-class control would return a null for "
                "the wrong reason. This never fires on the tabpfn backend."
            )
        return bar_distribution_pi(dist, self.y_best, recalibrator=self.recalibrator)
