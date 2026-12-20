"""Unit tests for ``mvbo.recalibration``.

Four property tests:

  1. ``apply_cdf_warp_to_bar`` with the identity warp returns the input
     unchanged (numerical roundtrip).
  2. ``apply_cdf_warp_to_bar`` with a known linear warp ``g(p) = ap + b``
     produces a bar whose PIT at any truth equals ``g(PIT_old(truth))``
     up to bin-discretisation error.
  3. ``IsotonicRecalibrator`` fit on a biased PIT history produces a
     warp that, applied to the same history, gives a PIT distribution
     uniform on [0, 1] (KS test cannot reject uniformity).
  4. ``ACIRecalibrator`` fed a PIT stream with mean 0.65 converges its
     internal bias correction to approximately ``-0.15`` (so warped PITs
     average to 0.5).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from mvbo.recalibration import (
    ACIRecalibrator,
    IsotonicRecalibrator,
    apply_cdf_warp_to_bar,
)
from mvbo.utils.calibration import _bar_pit


def _make_uniform_bar(n_bins: int = 200, lo: float = -3.0, hi: float = 3.0):
    """Bar predictive with uniform mass over [lo, hi] split into n_bins."""
    borders = torch.linspace(lo, hi, n_bins + 1, dtype=torch.float64)
    probs = torch.ones(n_bins, dtype=torch.float64) / n_bins
    widths = borders[1:] - borders[:-1]
    return borders, probs, widths


def _make_gaussian_bar(mu: float = 0.0, sigma: float = 1.0,
                      n_bins: int = 400, lo: float = -5.0, hi: float = 5.0):
    """Bar predictive that approximates N(mu, sigma^2) on a regular grid."""
    borders = torch.linspace(lo, hi, n_bins + 1, dtype=torch.float64)
    midpoints = 0.5 * (borders[1:] + borders[:-1])
    # density at midpoints; renormalise to sum to 1
    density = torch.exp(-0.5 * ((midpoints - mu) / sigma) ** 2)
    widths = borders[1:] - borders[:-1]
    probs = density * widths
    probs = probs / probs.sum()
    return borders, probs, widths


# ---------------------------------------------------------------------------
# 1. Identity warp roundtrip
# ---------------------------------------------------------------------------


def test_apply_cdf_warp_identity_returns_input():
    borders, probs, _ = _make_gaussian_bar()
    borders_out, probs_out = apply_cdf_warp_to_bar(borders, probs, lambda x: x)
    torch.testing.assert_close(borders_out, borders, atol=0.0, rtol=0.0)
    torch.testing.assert_close(probs_out, probs, atol=1e-12, rtol=1e-12)


def test_apply_cdf_warp_identity_via_tensor_lambda():
    """Same property but with a tensor-aware identity lambda."""
    borders, probs, _ = _make_uniform_bar()
    borders_out, probs_out = apply_cdf_warp_to_bar(
        borders, probs, lambda x: x.clone() if isinstance(x, torch.Tensor) else x
    )
    torch.testing.assert_close(probs_out, probs, atol=1e-12, rtol=1e-12)


# ---------------------------------------------------------------------------
# 2. Linear warp PIT correctness
# ---------------------------------------------------------------------------


def test_apply_cdf_warp_linear_pit_matches_warp_of_old_pit():
    """For g(p) = a*p + b with g(0)=b clipped to 0 and g(1)=a+b clipped to 1,
    PIT_new(y) should equal clip(g(PIT_old(y)), 0, 1) up to bin discretisation.
    """
    borders, probs, widths = _make_gaussian_bar()
    a, b = 0.7, 0.15
    g = lambda p: a * p + b  # noqa: E731 — terse warp definition

    borders_new, probs_new = apply_cdf_warp_to_bar(borders, probs, g)
    widths_new = borders_new[1:] - borders_new[:-1]

    # Check at five evenly-spaced truth values inside the bar support.
    for y in [-2.0, -1.0, 0.0, 1.0, 2.0]:
        pit_old = _bar_pit(borders, probs, widths, y)
        pit_new = _bar_pit(borders_new, probs_new, widths_new, y)
        expected = float(np.clip(a * pit_old + b, 0.0, 1.0))
        assert abs(pit_new - expected) < 5e-3, (
            f"At y={y}: pit_new={pit_new:.4f}, expected={expected:.4f}, "
            f"pit_old={pit_old:.4f}"
        )


def test_apply_cdf_warp_preserves_normalisation():
    """new_probs must sum to 1 within float tolerance."""
    borders, probs, _ = _make_gaussian_bar()
    # Two warps: linear bias and a sharper sigmoid-like power
    for g in [lambda p: 0.6 * p + 0.2, lambda p: p ** 2]:
        _, probs_new = apply_cdf_warp_to_bar(borders, probs, g)
        assert abs(float(probs_new.sum().item()) - 1.0) < 1e-10
        assert bool((probs_new >= 0).all().item())


# ---------------------------------------------------------------------------
# 3. Isotonic makes biased PITs uniform
# ---------------------------------------------------------------------------


def test_isotonic_warps_biased_history_to_uniform():
    """Generate a synthetic biased PIT sample (Beta(2,5) — concentrated low);
    fit isotonic on it; the warped values should pass a KS-uniformity test.
    """
    pytest.importorskip("sklearn")
    pytest.importorskip("scipy")
    from scipy.stats import kstest

    rng = np.random.default_rng(0)
    pit_history = rng.beta(2, 5, size=2000).tolist()

    recal = IsotonicRecalibrator(min_history=5)
    recal.update(pit_history)

    warped = recal.warp_cdf(np.asarray(pit_history))
    assert isinstance(warped, np.ndarray)
    assert warped.shape == (len(pit_history),)

    # Empirical-CDF mapping makes the warped PITs uniform on [1/(2n), 1-1/(2n)]
    # by construction (mid-rank quantiles). A KS test against U(0,1) should
    # comfortably pass.
    ks_stat, ks_p = kstest(warped, "uniform")
    assert ks_p > 0.05, f"Warped PIT not uniform: KS p={ks_p:.4f}, stat={ks_stat:.4f}"


def test_isotonic_below_min_history_is_identity():
    recal = IsotonicRecalibrator(min_history=10)
    recal.update([0.3, 0.4, 0.5])  # below min_history → no-op
    p = np.array([0.1, 0.5, 0.9])
    out = recal.warp_cdf(p)
    np.testing.assert_allclose(out, p)


def test_isotonic_bar_path_round_trips_through_apply_to_bar():
    """End-to-end: build a Gaussian bar, define a known shift, fit isotonic
    on PITs derived from the shifted truth distribution, apply to the bar,
    verify the recalibrated bar's PIT distribution is approximately uniform.
    """
    rng = np.random.default_rng(1)
    borders, probs, widths = _make_gaussian_bar(mu=0.0, sigma=1.0)

    # Sample truths from a shifted distribution (truth ~ N(0.5, 1)).
    # The predictive thinks the mean is 0 but reality is 0.5; PITs from the
    # uncalibrated bar will be biased low.
    y_truths = rng.normal(0.5, 1.0, size=500)
    pit_old = np.array([_bar_pit(borders, probs, widths, float(y)) for y in y_truths])
    assert pit_old.mean() > 0.55, "Synthetic bias check"

    recal = IsotonicRecalibrator(min_history=5)
    recal.update(pit_old.tolist())

    borders_new, probs_new = recal.apply_to_bar(borders, probs)
    widths_new = borders_new[1:] - borders_new[:-1]
    pit_new = np.array([_bar_pit(borders_new, probs_new, widths_new, float(y))
                        for y in y_truths])
    # New PIT distribution should be much closer to mean 0.5
    assert abs(pit_new.mean() - 0.5) < 0.03, f"recal pit mean {pit_new.mean():.3f}"


# ---------------------------------------------------------------------------
# 4. ACI drives bias to zero
# ---------------------------------------------------------------------------


def test_aci_converges_to_correct_bias():
    """PITs drawn around 0.65; ACI should converge alpha ≈ -0.15 so that
    warped PITs average to 0.5. Test with gamma=0.05 and 1000 steps —
    plenty of convergence headroom.
    """
    rng = np.random.default_rng(2)
    pit_stream = rng.normal(0.65, 0.05, size=1000).clip(0.0, 1.0).tolist()

    recal = ACIRecalibrator(gamma=0.05, alpha0=0.0)
    recal.update(pit_stream)

    assert abs(recal.alpha - (-0.15)) < 0.03, f"alpha={recal.alpha:.4f}"


def test_aci_with_uniform_pit_stays_near_zero():
    """A truly-uniform PIT stream should not push alpha away from 0."""
    rng = np.random.default_rng(3)
    pit_stream = rng.uniform(0.0, 1.0, size=2000).tolist()

    recal = ACIRecalibrator(gamma=0.05, alpha0=0.0)
    recal.update(pit_stream)

    # With gamma=0.05 the random walk has variance ~ gamma^2 * sum(t) / 12;
    # over 2000 iters that's still a few units of std before clipping.
    # But the *expected* value is 0, so the empirical mean of alpha
    # over the trace should be close to 0.
    trace = np.asarray(recal._history_trace)
    assert abs(trace.mean()) < 0.05, f"trace mean {trace.mean():.4f}"


def test_aci_warp_is_identity_before_any_update():
    recal = ACIRecalibrator(gamma=0.05, min_history=1)
    p = np.array([0.1, 0.5, 0.9])
    out = recal.warp_cdf(p)
    np.testing.assert_allclose(out, p)


def test_aci_warp_applied_to_bar_shifts_pit_mean():
    """End-to-end: ACI fitted to a biased PIT stream, applied to a bar
    predictive, should reduce |PIT_mean − 0.5|.
    """
    rng = np.random.default_rng(4)
    borders, probs, widths = _make_gaussian_bar(mu=0.0, sigma=1.0)

    y_truths = rng.normal(0.5, 1.0, size=300)
    pit_old = np.array([_bar_pit(borders, probs, widths, float(y)) for y in y_truths])

    recal = ACIRecalibrator(gamma=0.05, min_history=1)
    recal.update(pit_old.tolist())

    borders_new, probs_new = recal.apply_to_bar(borders, probs)
    widths_new = borders_new[1:] - borders_new[:-1]
    pit_new = np.array([_bar_pit(borders_new, probs_new, widths_new, float(y))
                        for y in y_truths])
    # ACI's scalar correction is coarser than isotonic, so the bound is looser.
    assert abs(pit_new.mean() - 0.5) < abs(pit_old.mean() - 0.5), (
        f"ACI failed to improve PIT mean: old={pit_old.mean():.3f}, "
        f"new={pit_new.mean():.3f}"
    )
