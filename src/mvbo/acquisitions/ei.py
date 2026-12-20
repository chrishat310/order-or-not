"""Expected Improvement acquisition function.

Supports both:
1. Gaussian EI (closed-form, for GP surrogates)
2. Bar distribution EI (exact, for TabPFN — see PFNs4BO Appendix F)
"""

from __future__ import annotations

import math

import numpy as np
import torch


def gaussian_ei(mean: torch.Tensor, variance: torch.Tensor, y_best: float) -> torch.Tensor:
    """Closed-form EI under a Gaussian predictive distribution.

    EI(x) = (y_best - mu) * Phi(z) + sigma * phi(z)
    where z = (y_best - mu) / sigma, assuming minimisation.

    Args:
        mean: (m,) predictive mean.
        variance: (m,) predictive variance.
        y_best: Best observed value (scalar), assuming minimisation.

    Returns:
        (m,) EI values.
    """
    sigma = variance.clamp(min=1e-9).sqrt()
    z = (y_best - mean) / sigma
    normal = torch.distributions.Normal(0.0, 1.0)
    ei = (y_best - mean) * normal.cdf(z) + sigma * normal.log_prob(z).exp()
    return ei.clamp(min=0.0)


def gaussian_ei_recalibrated(
    mean: torch.Tensor,
    variance: torch.Tensor,
    y_best: float,
    recalibrator: object,
    n_grid: int = 257,
) -> torch.Tensor:
    """EI under a *recalibrated* Gaussian predictive (Direction-D Tier-1).

    For minimisation, EI(x) = E[max(0, y_best - Y)] = ∫_{-∞}^{y_best} F(y) dy
    for any predictive CDF F. With the recalibrated CDF
    F_recal(y) = warp_cdf(Φ((y - μ)/σ)) and the substitution z = (y - μ)/σ,

        EI = σ · ∫_{-∞}^{z_best} g(z) dz,   g(z) = warp_cdf(Φ(z)),

    where z_best = (y_best - μ)/σ. The integrand g(z) is candidate-independent,
    so g and its cumulative integral G are computed once on a fixed z-grid and
    interpolated at each candidate's z_best — O(n_grid) + O(m), no per-candidate
    quadrature. Handles any monotone warp (isotonic / ACI) uniformly. With an
    identity warp this reduces (up to quadrature error) to the closed-form
    ``gaussian_ei``: ∫_{-∞}^{a} Φ(z) dz = aΦ(a) + φ(a).

    Args:
        mean: (m,) predictive mean.
        variance: (m,) predictive variance.
        y_best: best observed value (minimisation).
        recalibrator: a ``mvbo.recalibration.Recalibrator`` exposing
            ``warp_cdf``. Identity before its ``min_history`` is reached.
        n_grid: number of standardized grid points over [-8, 8].

    Returns:
        (m,) EI values.
    """
    sigma = variance.clamp(min=1e-9).sqrt().to(torch.float64)
    z = torch.linspace(-8.0, 8.0, n_grid, dtype=torch.float64)
    phi = torch.distributions.Normal(0.0, 1.0).cdf(z)  # Φ(z), (n_grid,)
    # g(z) = warp_cdf(Φ(z)); warp_cdf may return numpy (isotonic) or torch (ACI).
    g_raw = recalibrator.warp_cdf(phi.numpy())
    g = torch.as_tensor(np.asarray(g_raw, dtype=np.float64)).reshape(-1)  # (n_grid,)
    # Cumulative trapezoidal integral G(z_k) = ∫_{-8}^{z_k} g dz.
    dz = (z[1] - z[0]).item()
    seg = 0.5 * (g[1:] + g[:-1]) * dz
    G = torch.cat([torch.zeros(1, dtype=torch.float64), torch.cumsum(seg, dim=0)])  # (n_grid,)
    # Interpolate G at each candidate's z_best.
    z_best = ((y_best - mean.to(torch.float64)) / sigma).clamp(z[0], z[-1])  # (m,)
    idx = torch.searchsorted(z, z_best).clamp(1, n_grid - 1)
    z0, z1 = z[idx - 1], z[idx]
    frac = (z_best - z0) / (z1 - z0).clamp(min=1e-12)
    G_at = G[idx - 1] + frac * (G[idx] - G[idx - 1])  # (m,)
    ei = (sigma * G_at).clamp(min=0.0)
    return ei.to(mean.dtype)


def bar_distribution_ei(
    dist: object,
    y_best: float,
    recalibrator: object | None = None,
) -> torch.Tensor:
    """Exact EI from a TabPFN bar distribution (PFNs4BO, Appendix F).

    For a bar distribution over bins [l_i, u_i] with probability masses p_i,
    treating the within-bin density as uniform, the closed-form EI is:

        EI(x) = sum_i p_i * (1 / (u_i - l_i)) *
                       ∫_{l_i}^{min(y_best, u_i)} (y_best - y) dy

    The straddling bin (the one containing y_best) gets the correct partial
    contribution. Bins entirely below y_best reduce to p_i * (y_best - bin_center);
    bins entirely above contribute 0. This matches Janet Qian's
    `BarDistribution.ei` (sign-flipped: this convention is minimisation).

    This is exact — no Gaussian approximation required.

    Args:
        dist: TabPFN bar distribution object. Must have:
            .criterion.borders: (n_bins+1,) bin edges tensor
            .mean_from_logits(logits) or similar to get probabilities.
            .logits: (m, n_bins) raw logits per test point.
        y_best: Best observed value (scalar), assuming minimisation.
        recalibrator: optional ``mvbo.recalibration.Recalibrator``. When
            provided, the bar distribution's per-bin probabilities are
            remapped via the recalibrator's fitted CDF warp before EI is
            computed. Bin borders are unchanged. This is the Direction-D
            Tier-1 integration point (isotonic / ACI).

    Returns:
        (m,) EI values.
    """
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

    # Direction-D Tier-1 recalibration: remap per-bin probabilities via the
    # fitted CDF warp. Borders are unchanged (the bar predictive's support is
    # preserved). The recalibrator is applied per test-point row.
    if recalibrator is not None:
        from mvbo.recalibration.bar_predictive_wrap import apply_cdf_warp_to_bar

        # The warp runs through numpy (sklearn isotonic / scalar ACI) and returns CPU
        # tensors, while pip tabpfn>=8 keeps logits and borders on the model device.
        # Warp on CPU, then put probs back on the device the borders live on so the
        # EI product below is single-device (this raised "Expected all tensors to be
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

    # PFNs4BO Appendix F / Janet's BarDistribution.ei (sign-flipped to minimisation).
    # For each bin [l_i, u_i] with uniform density and probability mass p_i, the
    # exact expected improvement contribution is
    #     (1 / (u_i - l_i)) * ∫_{l_i}^{clamp(y_best, l_i, u_i)} (y_best - y) dy
    #     = (y_best * (clamp - l_i) - (clamp² - l_i²) / 2) / (u_i - l_i)
    # which reduces to (y_best - bin_center) when the entire bin is below y_best,
    # and to 0 when the entire bin is above y_best. The straddling bin (the one
    # that contains y_best) gets the correct partial-improvement contribution
    # rather than the bin-center over/underestimate the previous code produced.
    lower = torch.as_tensor(borders[:-1], dtype=torch.float64)
    upper = torch.as_tensor(borders[1:], dtype=torch.float64)
    width = (upper - lower).clamp(min=1e-12)
    # borders may live on CUDA (pip tabpfn>=8 keeps the criterion on the model
    # device; the vendored fork returned CPU tensors) — build the y_best tensor
    # on the same device or clamp() raises a cpu/cuda mismatch.
    clamped = torch.as_tensor(
        y_best, dtype=torch.float64, device=lower.device
    ).clamp(lower, upper)
    bucket_contrib = (
        y_best * (clamped - lower) - (clamped.pow(2) - lower.pow(2)) / 2
    ) / width
    bucket_contrib = bucket_contrib.clamp(min=0.0)  # numerical leakage guard
    ei = (probs * bucket_contrib.unsqueeze(0)).sum(dim=-1)  # (m,)
    return ei


class ExpectedImprovement:
    """Expected Improvement acquisition function.

    Automatically uses bar distribution EI when a full distribution is
    available, falling back to Gaussian EI from (mean, variance).

    Convention: minimisation. Higher EI = better candidate.
    """

    def __init__(
        self,
        y_best: float,
        use_bar_distribution: bool = True,
        recalibrator: object | None = None,
    ) -> None:
        """
        Args:
            y_best: Best observed objective value so far (assuming minimisation).
            use_bar_distribution: If True and predict_distribution() is available,
                use exact bar-distribution EI instead of Gaussian EI.
            recalibrator: optional ``mvbo.recalibration.Recalibrator``. When
                provided, the predictive CDF is recalibrated via the fitted
                warp before EI is computed — bar predictive via
                ``bar_distribution_ei`` (TabPFN), Gaussian predictive via
                ``gaussian_ei_recalibrated`` (GP / hebo_gp_ei).
        """
        self.y_best = y_best
        self.use_bar_distribution = use_bar_distribution
        self.recalibrator = recalibrator

    def __call__(
        self,
        X: torch.Tensor,
        surrogate,
    ) -> torch.Tensor:
        """Evaluate EI at candidate points X.

        Args:
            X: (m, d) candidate points.
            surrogate: Fitted BaseSurrogate instance.

        Returns:
            (m,) EI values.
        """
        if self.use_bar_distribution:
            dist = surrogate.predict_distribution(X)
            if dist is not None:
                return bar_distribution_ei(dist, self.y_best, recalibrator=self.recalibrator)

        mean, variance = surrogate.predict(X)
        if self.recalibrator is not None:
            return gaussian_ei_recalibrated(mean, variance, self.y_best, self.recalibrator)
        return gaussian_ei(mean, variance, self.y_best)
