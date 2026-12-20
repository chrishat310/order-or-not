r"""Calibration diagnostics — PIT + multimodal-aware suite.

For a surrogate's predictive CDF :math:`\hat F_x(y)`, the **PIT** at an
observation :math:`(x, y)` is :math:`u = \hat F_x(y)`. Uniform PIT across
many :math:`(x, y)` pairs is *necessary but not sufficient* for calibration
when the predictive can be multimodal (Gneiting, Balabdaoui & Raftery 2007,
JRSS-B 69:243). TabPFN's bar distribution is structurally allowed to be
multimodal, so PIT is paired here with a proper-scoring-rule suite that
catches mode-mass placement, sharpness, and modality:

* ``pit``         — marginal quantile coverage (Dawid 1984 prequential PIT)
* ``nll``         — :math:`-\log \hat p(y \mid x)`; local proper score (Good 1952)
* ``crps``        — Continuous Ranked Probability Score (Matheson–Winkler 1976;
                    Hersbach 2000 reliability decomposition); strictly proper,
                    integrates calibration *and* sharpness in one number
* ``n_modes``     — count of local maxima in the predictive density
                    (multimodality rate diagnostic)
* ``entropy``     — differential entropy of the predictive (sharpness, nats)
* ``width_5_95``  — :math:`\hat F^{-1}(0.95) - \hat F^{-1}(0.05)`; 90% predictive
                    interval width in y-units (sharpness in observation units)
* ``q10/q25/q50/q75/q90`` — predictive quantiles; enable per-quantile
                    reliability diagrams (Kuleshov, Fenner & Ermon 2018,
                    Romano, Patterson & Candès 2019)

All quantities have closed forms on the piecewise-linear bar CDF and the
Gaussian fallback; they add ~1 ms to per-iter BO logging.
"""

from __future__ import annotations

import math
from typing import Any

import torch


_DIAGNOSTIC_KEYS: tuple[str, ...] = (
    "pit", "nll", "crps", "n_modes", "entropy", "width_5_95",
    "q10", "q25", "q50", "q75", "q90",
)


def pit_at_x(surrogate: Any, x: torch.Tensor, y: float) -> float:
    r"""Backward-compat: return only the PIT scalar.

    Thin wrapper over :func:`calibration_diagnostics_at_x` that skips the
    expensive metrics (NLL, CRPS, quantiles, modality). Existing call sites
    that only need PIT continue to work unchanged.
    """
    return calibration_diagnostics_at_x(surrogate, x, y, _pit_only=True)["pit"]


def gaussian_calibration_diagnostics(mu: float, sigma: float, y: float) -> dict[str, float]:
    """Compute the diagnostic suite for a Gaussian predictive given (μ, σ).

    Direct entry point for baseline wrappers (HEBO, SMAC, TuRBO) whose
    optimizer libraries expose ``predict()`` returning ``(mean, var)``
    without conforming to the mvbo ``BaseSurrogate`` interface. Saves the
    cost of constructing a stub surrogate just to satisfy
    :func:`calibration_diagnostics_at_x`.

    Args:
        mu: Predictive mean.
        sigma: Predictive standard deviation (will be floored at 1e-12).
        y: Scalar observation.

    Returns:
        Dict with the same keys as :func:`calibration_diagnostics_at_x`.
    """
    return _gaussian_diagnostics(float(mu), max(float(sigma), 1e-12), float(y))


def all_nan_diagnostics() -> dict[str, float]:
    """Return an all-``nan`` diagnostic dict — for baseline error paths."""
    return _all_nan()


def calibration_diagnostics_at_x(
    surrogate: Any,
    x: torch.Tensor,
    y: float,
    *,
    _pit_only: bool = False,
) -> dict[str, float]:
    r"""Return the full calibration diagnostic suite at the proposed point.

    Tries the bar-distribution path first via ``surrogate.predict_distribution``;
    falls back to a Gaussian posterior via ``surrogate.predict`` when no bar
    output is available. Returns an all-``nan`` dict if prediction fails.

    Args:
        surrogate: Fitted ``BaseSurrogate`` (GP, TabPFN, PFNs4BO, …).
        x: ``(d,)`` or ``(1, d)`` query point in transformed input space.
        y: Scalar observation in transformed output space.
        _pit_only: Internal — when True, only ``pit`` is populated; the rest
            are ``nan``. Used by the backward-compat :func:`pit_at_x` wrapper.

    Returns:
        Dict with keys defined in ``_DIAGNOSTIC_KEYS``; every value is a Python
        float. Individual metrics that fail return ``nan`` (others are still
        computed). ``inf`` is possible for NLL when the observation falls in a
        zero-density region; downstream logging should handle ``inf`` and
        ``nan`` as "skip", not as a hard error.
    """
    if x.ndim == 1:
        x = x.unsqueeze(0)
    if x.shape[0] != 1:
        # Batch BO — take the first row; diagnostic is one-per-evaluation.
        x = x[:1]

    try:
        dist = surrogate.predict_distribution(x)
    except (NotImplementedError, RuntimeError, AttributeError):
        dist = None
    except Exception:  # noqa: BLE001 — surrogate APIs vary; degrade gracefully
        return _all_nan()

    if dist is not None:
        bar_result = _bar_distribution_diagnostics(dist, y, pit_only=_pit_only)
        if bar_result is not None:
            return bar_result

    # Gaussian fallback (GP, HEBO-GP base, etc.).
    try:
        mean, variance = surrogate.predict(x)
    except Exception:  # noqa: BLE001
        return _all_nan()
    mu = float(mean.squeeze().item()) if hasattr(mean, "item") else float(mean)
    var = float(variance.squeeze().item()) if hasattr(variance, "item") else float(variance)
    sigma = math.sqrt(max(var, 1e-12))
    return _gaussian_diagnostics(mu, sigma, float(y), pit_only=_pit_only)


# ---------------------------------------------------------------------------
# Internals — bar distribution
# ---------------------------------------------------------------------------


def _all_nan() -> dict[str, float]:
    return {k: math.nan for k in _DIAGNOSTIC_KEYS}


def _pit_bar_distribution(dist: Any, y: float) -> float | None:
    r"""Backward-compat alias used by the prior PIT-only callers.

    Returns ``F(y)`` for a TabPFN/PFNs4BO bar distribution, or ``None`` if
    the distribution doesn't expose the expected ``borders + (logits or
    probabilities)`` shape.
    """
    extracted = _extract_bar_distribution(dist)
    if extracted is None:
        return None
    borders, probs, widths = extracted
    return _bar_pit(borders, probs, widths, y)


def _extract_bar_distribution(
    dist: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Return ``(borders, probs, widths)`` on float64, or ``None`` if unrecognised.

    Handles the two bar-distribution shapes we see in the wild:
      * TabPFN/PFNs4BO dict — ``{"criterion": ..., "logits": ...}``
      * BoTorch-community ``BoundedRiemannPosterior`` — exposes
        ``borders`` + ``probabilities`` attributes directly.
    """
    if isinstance(dist, dict):
        try:
            borders_raw = dist["criterion"].borders
            logits = dist["logits"]
            probs = torch.softmax(torch.as_tensor(logits), dim=-1).to(torch.float64)
        except (KeyError, TypeError, AttributeError):
            return None
    elif hasattr(dist, "borders") and hasattr(dist, "probabilities"):
        borders_raw = dist.borders
        probs = torch.as_tensor(dist.probabilities, dtype=torch.float64)
    else:
        return None

    if probs.ndim == 3 and probs.shape[0] == 1:
        probs = probs.squeeze(0)
    if probs.ndim == 2 and probs.shape[0] == 1:
        probs = probs.squeeze(0)
    if probs.ndim != 1:
        # Multiple test points but we asked for one — take the first row.
        probs = probs.reshape(-1, probs.shape[-1])[0]

    borders = torch.as_tensor(borders_raw, dtype=torch.float64)
    widths = (borders[1:] - borders[:-1]).clamp(min=1e-12)
    return borders, probs, widths


def _bar_pit(
    borders: torch.Tensor, probs: torch.Tensor, widths: torch.Tensor, y: float
) -> float:
    """PIT for a bar distribution given pre-extracted ``(borders, probs, widths)``."""
    lower = borders[:-1]
    y_t = torch.as_tensor(y, dtype=torch.float64)
    contrib = ((y_t - lower) / widths).clamp(min=0.0, max=1.0)
    return float((probs * contrib).sum().item())


def _bar_distribution_diagnostics(
    dist: Any, y: float, *, pit_only: bool = False
) -> dict[str, float] | None:
    extracted = _extract_bar_distribution(dist)
    if extracted is None:
        return None
    borders, probs, widths = extracted

    result = _all_nan()
    try:
        result["pit"] = _bar_pit(borders, probs, widths, y)
    except Exception:  # noqa: BLE001
        result["pit"] = math.nan

    if pit_only:
        return result

    y_f = float(y)
    n = int(probs.numel())
    b_first = float(borders[0].item())
    b_last = float(borders[-1].item())

    # NLL = -log f̂(y). Density is uniform-within-bin: probs[i] / widths[i].
    try:
        bin_idx = int(torch.searchsorted(
            borders, torch.tensor(y_f, dtype=torch.float64), right=True
        ).item()) - 1
        bin_idx = max(0, min(bin_idx, n - 1))
        density = float((probs[bin_idx] / widths[bin_idx]).item())
        if density > 0:
            nll = -math.log(density)
            # Out-of-support penalty in units of mean bin width so the value
            # stays finite and ordered.
            mean_w = float(widths.mean().item())
            if y_f < b_first:
                nll += (b_first - y_f) / max(mean_w, 1e-12)
            elif y_f > b_last:
                nll += (y_f - b_last) / max(mean_w, 1e-12)
            result["nll"] = nll
        else:
            result["nll"] = math.inf
    except Exception:  # noqa: BLE001
        result["nll"] = math.nan

    try:
        result["crps"] = _bar_crps(borders, probs, widths, y_f)
    except Exception:  # noqa: BLE001
        result["crps"] = math.nan

    try:
        result["n_modes"] = float(_count_bar_modes(probs))
    except Exception:  # noqa: BLE001
        result["n_modes"] = math.nan

    # Differential entropy of the piecewise-uniform density:
    #   H = -∑_i p_i log(p_i / w_i)
    # where p_i is bin probability and w_i is bin width. p_i = 0 bins
    # contribute 0 in the limit p log p → 0.
    try:
        mask = probs > 1e-12
        if mask.any():
            entropy = -float(
                (probs[mask] * torch.log(probs[mask] / widths[mask])).sum().item()
            )
        else:
            entropy = math.nan
        result["entropy"] = entropy
    except Exception:  # noqa: BLE001
        result["entropy"] = math.nan

    try:
        cumprobs = torch.cumsum(probs, dim=0).to(torch.float64)
        for tau, key in (
            (0.10, "q10"), (0.25, "q25"), (0.50, "q50"),
            (0.75, "q75"), (0.90, "q90"),
        ):
            result[key] = _bar_quantile(borders, probs, widths, cumprobs, tau)
        q05 = _bar_quantile(borders, probs, widths, cumprobs, 0.05)
        q95 = _bar_quantile(borders, probs, widths, cumprobs, 0.95)
        result["width_5_95"] = q95 - q05
    except Exception:  # noqa: BLE001
        for key in ("q10", "q25", "q50", "q75", "q90", "width_5_95"):
            result[key] = math.nan

    return result


def _bar_crps(
    borders: torch.Tensor, probs: torch.Tensor, widths: torch.Tensor, y: float
) -> float:
    r"""Closed-form CRPS for a piecewise-linear bar distribution.

    .. math::
       \text{CRPS}(F, y) = \int_{-\infty}^{\infty} (F(z) - \mathbb{1}[z \ge y])^2 dz

    Within each bin :math:`[l_i, u_i]`, :math:`F(z) = F_l + d_i (z - l_i)`
    with density :math:`d_i = p_i / w_i`. The integrand is then a quadratic
    in :math:`z`, integrable in closed form. Out-of-support contribution is
    added when :math:`y` falls outside the bar support (then ``F`` is 0 or 1
    over the gap while the step function ``H(z - y)`` differs).
    """
    cumprobs = torch.cumsum(probs, dim=0).to(torch.float64)
    n = int(probs.numel())
    b_first = float(borders[0].item())
    b_last = float(borders[-1].item())

    crps = 0.0
    if y < b_first:
        crps += b_first - y
    elif y > b_last:
        crps += y - b_last

    for i in range(n):
        l = float(borders[i].item())
        u = float(borders[i + 1].item())
        w = float(widths[i].item())
        if w <= 0:
            continue
        fl = float(cumprobs[i - 1].item()) if i > 0 else 0.0
        fu = float(cumprobs[i].item())
        density = float(probs[i].item()) / w

        if u <= y:
            # Bin entirely below y: H = 0.
            if density > 0:
                crps += (fu ** 3 - fl ** 3) / (3.0 * density)
            else:
                crps += fl ** 2 * w
        elif l >= y:
            # Bin entirely above y: H = 1.
            if density > 0:
                crps += ((fu - 1.0) ** 3 - (fl - 1.0) ** 3) / (3.0 * density)
            else:
                crps += (fl - 1.0) ** 2 * w
        else:
            # Bin contains y: split at y.
            f_at_y = fl + density * (y - l)
            if density > 0:
                crps += (f_at_y ** 3 - fl ** 3) / (3.0 * density)
                crps += ((fu - 1.0) ** 3 - (f_at_y - 1.0) ** 3) / (3.0 * density)
            else:
                crps += fl ** 2 * (y - l) + (fl - 1.0) ** 2 * (u - y)

    return crps


def _bar_quantile(
    borders: torch.Tensor,
    probs: torch.Tensor,
    widths: torch.Tensor,
    cumprobs: torch.Tensor,
    q: float,
) -> float:
    r"""Inverse CDF :math:`\hat F^{-1}(q)` for a piecewise-linear bar distribution."""
    if q <= 0.0:
        return float(borders[0].item())
    if q >= 1.0:
        return float(borders[-1].item())
    bin_idx = int(torch.searchsorted(
        cumprobs, torch.tensor(q, dtype=torch.float64), right=False
    ).item())
    bin_idx = max(0, min(bin_idx, int(probs.numel()) - 1))
    f_lower = float(cumprobs[bin_idx - 1].item()) if bin_idx > 0 else 0.0
    p_bin = float(probs[bin_idx].item())
    w_bin = float(widths[bin_idx].item())
    if p_bin <= 0:
        return float(borders[bin_idx].item())
    return float(borders[bin_idx].item()) + (q - f_lower) * w_bin / p_bin


def _count_bar_modes(probs: torch.Tensor, min_prominence: float = 0.05) -> int:
    r"""Count local maxima in ``probs`` above ``min_prominence * max(probs)``.

    A bin :math:`i` counts as a mode iff it is strictly greater than its
    left neighbour AND greater-or-equal to its right neighbour AND exceeds
    the prominence floor. The asymmetric strict/non-strict pair single-counts
    plateaus by picking the *leftmost* tied bin (e.g. a discretised Gaussian
    centred between two bins, which TabPFN's 5000-bin head produces routinely,
    yields exactly one mode rather than zero). The prominence floor filters
    out softmax noise so sub-percent fluctuations don't inflate the count.
    """
    n = int(probs.numel())
    if n == 0:
        return 0
    if n == 1:
        return 1
    p = probs.to(torch.float64)
    max_p = float(p.max().item())
    if max_p <= 0:
        return 0
    threshold = min_prominence * max_p
    neg_inf = torch.tensor([float("-inf")], dtype=torch.float64)
    left = torch.cat([neg_inf, p[:-1]])
    right = torch.cat([p[1:], neg_inf])
    # Strict on left, non-strict on right: each plateau contributes one mode
    # at its leftmost bin.
    is_mode = (p > left) & (p >= right) & (p >= threshold)
    return int(is_mode.sum().item())


# ---------------------------------------------------------------------------
# Internals — Gaussian fallback
# ---------------------------------------------------------------------------


def _gaussian_diagnostics(
    mu: float, sigma: float, y: float, *, pit_only: bool = False
) -> dict[str, float]:
    result = _all_nan()
    sigma = max(sigma, 1e-12)
    z = (y - mu) / sigma
    Phi_z = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    result["pit"] = Phi_z

    if pit_only:
        return result

    # NLL of N(mu, sigma^2) at y.
    result["nll"] = 0.5 * math.log(2.0 * math.pi * sigma * sigma) + 0.5 * z * z

    # CRPS for a Gaussian (Gneiting & Raftery 2007, eq. 18):
    #   CRPS = sigma * { z (2Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi) }
    phi_z = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    result["crps"] = sigma * (
        z * (2.0 * Phi_z - 1.0) + 2.0 * phi_z - 1.0 / math.sqrt(math.pi)
    )

    # Gaussian is always unimodal.
    result["n_modes"] = 1.0

    # Differential entropy of N(mu, sigma^2): 0.5 log(2 pi e sigma^2).
    result["entropy"] = 0.5 * math.log(2.0 * math.pi * math.e * sigma * sigma)

    # Quantiles via the inverse standard-normal CDF (torch.special.ndtri).
    try:
        ndtri = torch.special.ndtri
        for tau, key in (
            (0.10, "q10"), (0.25, "q25"), (0.50, "q50"),
            (0.75, "q75"), (0.90, "q90"),
        ):
            z_tau = float(ndtri(torch.tensor(tau, dtype=torch.float64)).item())
            result[key] = mu + sigma * z_tau
        z_05 = float(ndtri(torch.tensor(0.05, dtype=torch.float64)).item())
        z_95 = float(ndtri(torch.tensor(0.95, dtype=torch.float64)).item())
        result["width_5_95"] = sigma * (z_95 - z_05)
    except Exception:  # noqa: BLE001
        for key in ("q10", "q25", "q50", "q75", "q90", "width_5_95"):
            result[key] = math.nan

    return result
