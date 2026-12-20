"""Unit tests for ``mvbo.acquisitions.pi`` — the probability-of-improvement
acquisition that is the in-class control for Proposition prop:c3-quantile.

Seven tests, per the PI-rung implementation plan:

  A. Correctness: ``bar_distribution_pi`` equals ``_bar_pit`` (the same CDF
     readout mvbo's own calibration code computes) to float64 tolerance.
  B. The recalibration map reaches PI: raw / convex-warped / concave-warped
     PI value vectors are all pairwise distinct on the same predictive.
  C. PI's argmax changes when the recalibration map changes — the genuine
     hazard a values-only test (B) cannot see, built from the documented
     mechanism (the chord-vs-curve gap of interpolating a nonlinear warp
     inside a bin).
  D. Rank invariance at bin borders — the honestly-scoped version of the
     proposition: exact at a border, not claimed elsewhere.
  E. Positive control: the same warp DOES reorder EI on a crossing pair,
     which is what makes D informative rather than vacuous.
  F. PI and EI agree (same ranking) on a stochastically-ordered family
     whose CDFs never cross, with the non-crossing premise itself checked.
  G. The BO loop's dispatch threads the recalibrator into PI exactly as it
     does into EI — the unit-level version of the section-3c hazard: a PI
     wired like ``pbest``/``thompson``/``ucb``/``mace`` (which silently
     ignore ``bo.recalibrator_name``) would make the whole campaign a null
     for the wrong reason.

Constructions for C, D, E and F were verified numerically against the actual
``bar_distribution_pi`` / ``bar_distribution_ei`` implementations before
being fixed here (not derived by hand and assumed to hold).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from mvbo.acquisitions.ei import bar_distribution_ei
from mvbo.acquisitions.pi import ProbabilityOfImprovement, bar_distribution_pi
from mvbo.bo_loop import BayesianOptimizationLoop, BOConfig
from mvbo.utils.calibration import _bar_pit


# ---------------------------------------------------------------------------
# Shared stubs
# ---------------------------------------------------------------------------


class _Dist:
    """Pip-v3 shape: an object exposing .borders / .probabilities directly.

    This is the shape ``surrogates/tabpfn_surrogate.py:416-442`` returns on
    the campaign's actual instrument.
    """

    def __init__(self, borders: torch.Tensor, probabilities: torch.Tensor) -> None:
        self.borders = borders
        self.probabilities = probabilities


class _Crit:
    """Minimal stand-in for TabPFN's FullSupportBarDistribution: carries
    only the .borders attribute the dict-shape unpack reads."""

    def __init__(self, borders: torch.Tensor) -> None:
        self.borders = borders


def _make_dict_dist(borders: torch.Tensor, probs: torch.Tensor) -> dict:
    """Vendored-v2-fork shape: {"criterion": ..., "logits": ...}."""
    return {"criterion": _Crit(borders), "logits": probs.log()}


class _PowerWarp:
    """Tiny stub recalibrator: g(u) = u**power, monotone non-decreasing on
    [0, 1] with g(0)=0, g(1)=1 for any power > 0. power=2 is convex,
    power=0.5 is concave. Handles both the tensor-aware and scalar-fallback
    call paths ``apply_cdf_warp_to_bar`` tries."""

    def __init__(self, power: float) -> None:
        self.power = power

    def warp_cdf(self, p):
        if isinstance(p, torch.Tensor):
            return p.clamp(0.0, 1.0) ** self.power
        import numpy as np

        return np.clip(p, 0.0, 1.0) ** self.power


# ---------------------------------------------------------------------------
# Test A -- correctness against _bar_pit
# ---------------------------------------------------------------------------


def test_pi_matches_bar_pit_correctness():
    """bar_distribution_pi(dist, y) == _bar_pit(borders, probs, widths, y)
    to float64 tolerance, at three thresholds: below support, inside a bin,
    above support. Object (pip-v3) shape."""
    torch.manual_seed(0)
    borders = torch.linspace(-3.0, 3.0, 21, dtype=torch.float64)
    raw = torch.rand(20, dtype=torch.float64) + 0.1
    probs = raw / raw.sum()
    widths = (borders[1:] - borders[:-1]).clamp(min=1e-12)
    dist = _Dist(borders, probs)

    for y in (-10.0, 0.13, 10.0):  # below support / inside a bin / above support
        pi_val = bar_distribution_pi(dist, y)
        ref = _bar_pit(borders, probs, widths, y)
        assert torch.allclose(
            pi_val, torch.tensor(ref, dtype=torch.float64), atol=1e-12
        ), f"y={y}: bar_distribution_pi={pi_val.item()!r} != _bar_pit={ref!r}"


# ---------------------------------------------------------------------------
# Test B -- the recalibration map reaches PI (values)
# ---------------------------------------------------------------------------


def test_recalibration_reaches_pi_values():
    """Raw / convex-warped / concave-warped PI are all pairwise NOT allclose
    on the same predictive. Dict (vendored-fork) shape, three candidates.
    This is the unit-level guard against a PI that silently ignores the
    recalibrator and returns three identical vectors (the section-3c
    hazard, at the value level)."""
    n_bins = 50
    borders = torch.linspace(-5.0, 5.0, n_bins + 1, dtype=torch.float64)
    midpoints = 0.5 * (borders[1:] + borders[:-1])
    widths = borders[1:] - borders[:-1]
    rows = []
    for shift in (-1.0, 0.0, 1.0):
        density = torch.exp(-0.5 * ((midpoints - shift) ** 2))
        p = density * widths
        rows.append(p / p.sum())
    dist = _make_dict_dist(borders, torch.stack(rows))

    y_best = 0.0
    pi_raw = bar_distribution_pi(dist, y_best, recalibrator=None)
    pi_g1 = bar_distribution_pi(dist, y_best, recalibrator=_PowerWarp(2.0))  # convex
    pi_g2 = bar_distribution_pi(dist, y_best, recalibrator=_PowerWarp(0.5))  # concave

    assert not torch.allclose(pi_raw, pi_g1), (pi_raw, pi_g1)
    assert not torch.allclose(pi_raw, pi_g2), (pi_raw, pi_g2)
    assert not torch.allclose(pi_g1, pi_g2), (pi_g1, pi_g2)


# ---------------------------------------------------------------------------
# Test C -- PI's argmax changes when the recalibration map changes
# ---------------------------------------------------------------------------


def test_pi_argmax_changes_with_recalibration_map():
    """Construct a crossing pair under a nonlinear warp.

    Mechanism (documented in ``bar_distribution_pi``'s docstring):
    ``apply_cdf_warp_to_bar`` matches g(F_old) EXACTLY at bin borders and
    spreads the per-bin mass uniformly, so PI at a threshold *inside* a bin
    reads the chord between g(F(b_j)) and g(F(b_{j+1})) rather than
    g(F(y)). For a nonlinear g the chord gap depends on the candidate's own
    (F(b_j), F(b_{j+1})) -- i.e. how much mass that bin carries -- so it is
    NOT a common monotone function of the raw PI, and two candidates can
    swap.

    Construction: shared borders [0, 1, 2, 3, 4], threshold y=2.5 sits
    exactly mid-bin (t=0.5) in bin [2, 3] for both candidates.
      - Candidate A carries 80% of its mass in that bin (large chord gap):
        probs = [0.05, 0.05, 0.80, 0.10], raw PI = F(2) + 0.5*0.80 = 0.50.
      - Candidate B carries 2% of its mass in that bin (near-zero gap):
        probs = [0.30, 0.21, 0.02, 0.47], raw PI = F(2) + 0.5*0.02 = 0.52.
    Raw PI(A) = 0.50 is slightly below raw PI(B) = 0.52. A strongly convex
    warp g(u) = u**2 lifts the chord for A's high-mass bin far more than
    B's near-empty one: with t=0.5 the warped PI is
    g(F(b_j)) + 0.5*(new bin mass) = mean(a1,a2)**2 + (a2-a1)**2/4, so A's
    large gap (a2-a1=0.80) adds +0.16 while B's tiny gap (0.02) adds
    +0.0001 -- enough to flip the order. Verified numerically below; the
    four values are printed in the assertion message rather than asserted
    blind.
    """
    borders = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
    y = 2.5
    warp = _PowerWarp(2.0)

    probs_a = torch.tensor([0.05, 0.05, 0.80, 0.10], dtype=torch.float64)
    probs_b = torch.tensor([0.30, 0.21, 0.02, 0.47], dtype=torch.float64)
    dist = _Dist(borders, torch.stack([probs_a, probs_b]))

    pi_raw = bar_distribution_pi(dist, y)
    pi_warp = bar_distribution_pi(dist, y, recalibrator=warp)

    raw_a, raw_b = pi_raw[0].item(), pi_raw[1].item()
    warp_a, warp_b = pi_warp[0].item(), pi_warp[1].item()

    msg = (
        f"raw PI(A)={raw_a:.6f}, raw PI(B)={raw_b:.6f}, "
        f"warped PI(A)={warp_a:.6f}, warped PI(B)={warp_b:.6f}"
    )
    assert raw_a < raw_b, f"raw ordering not as constructed: {msg}"
    assert warp_a > warp_b, f"argmax did not flip under the warp: {msg}"
    assert torch.argmax(pi_raw).item() != torch.argmax(pi_warp).item(), msg


# ---------------------------------------------------------------------------
# Test D -- rank invariance at bin borders (the proposition, honestly scoped)
# ---------------------------------------------------------------------------


def test_pi_rank_invariant_at_bin_border():
    """When the threshold falls EXACTLY on a bin border, PI reduces to
    F(border) with no interpolation, so apply_cdf_warp_to_bar's border-exact
    property (g(F_old) matched exactly at every border) makes
    PI_warped = g(PI_raw) exactly for a strictly increasing g. Six
    candidates with distinct cumulative mass at the border; assert the
    warped ranking equals the raw ranking element-wise and Spearman rho is
    (numerically) 1.0.

    This claim is scoped to the border case ONLY -- Test C shows the
    corresponding claim fails generally, once the threshold sits inside a
    bin and the warp is nonlinear. Nobody should read this test as an
    unconditional invariance claim.
    """
    borders = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
    mass_below = torch.tensor([0.05, 0.12, 0.30, 0.42, 0.66, 0.91], dtype=torch.float64)
    probs = torch.stack(
        [torch.stack([m / 2, m / 2, (1 - m) / 2, (1 - m) / 2]) for m in mass_below]
    )
    dist = _Dist(borders, probs)

    y = 2.0  # exactly borders[2] -- a bin border, not an interior point
    pi_raw = bar_distribution_pi(dist, y)
    pi_warp = bar_distribution_pi(dist, y, recalibrator=_PowerWarp(2.0))

    assert torch.allclose(pi_raw, mass_below, atol=1e-10)
    assert torch.equal(torch.argsort(pi_raw), torch.argsort(pi_warp))
    rho = spearmanr(pi_raw.numpy(), pi_warp.numpy()).statistic
    assert rho == pytest.approx(1.0, abs=1e-9), f"Spearman rho={rho}"


# ---------------------------------------------------------------------------
# Test E -- positive control: the same warp DOES reorder EI
# ---------------------------------------------------------------------------


def test_same_warp_reorders_ei_positive_control():
    """A test that passed on both EI and PI would be testing nothing; this
    is what makes Test D informative. Same borders/threshold shape as Test
    C's construction, with probabilities tuned (by numerical search against
    the real ``bar_distribution_ei``, not hand-derived) so that raw EI(A) <
    raw EI(B) but the g(u)=u**2 warp used in Test D flips the order."""
    borders = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
    y_best = 2.5
    warp = _PowerWarp(2.0)

    probs_a = torch.tensor([0.0904, 0.5443, 0.2605, 0.1048], dtype=torch.float64)
    probs_b = torch.tensor([0.3185, 0.2662, 0.0329, 0.3824], dtype=torch.float64)
    dist = _Dist(borders, torch.stack([probs_a, probs_b]))

    ei_raw = bar_distribution_ei(dist, y_best)
    ei_warp = bar_distribution_ei(dist, y_best, recalibrator=warp)

    raw_a, raw_b = ei_raw[0].item(), ei_raw[1].item()
    warp_a, warp_b = ei_warp[0].item(), ei_warp[1].item()
    msg = (
        f"raw EI(A)={raw_a:.6f}, raw EI(B)={raw_b:.6f}, "
        f"warped EI(A)={warp_a:.6f}, warped EI(B)={warp_b:.6f}"
    )
    assert raw_a < raw_b, f"raw ordering not as constructed: {msg}"
    assert warp_a > warp_b, f"EI order did not flip under the warp: {msg}"


# ---------------------------------------------------------------------------
# Test F -- PI and EI agree in the limit they coincide
# ---------------------------------------------------------------------------


def test_pi_and_ei_agree_on_noncrossing_family():
    """On a family of candidates whose CDFs are pointwise ordered and never
    cross (a common shape shifted by increasing location offsets across the
    same border grid), both PI and EI are monotone in that order, so they
    must rank the candidates identically. The non-crossing premise is
    checked in the test itself, not assumed."""
    n_bins = 10
    borders = torch.linspace(0.0, 10.0, n_bins + 1, dtype=torch.float64)
    shape = torch.tensor([0.4, 0.3, 0.2, 0.1], dtype=torch.float64)
    rows = []
    for k in range(5):
        row = torch.zeros(n_bins, dtype=torch.float64)
        row[k : k + 4] = shape
        rows.append(row)
    probs = torch.stack(rows)
    dist = _Dist(borders, probs)

    # Check the premise: CDFs pointwise ordered (candidate k stochastically
    # dominates candidate k+1 -- more mass at higher bin indices).
    cdf = probs.cumsum(dim=-1)
    for i in range(5):
        for j in range(i + 1, 5):
            assert (cdf[i] >= cdf[j] - 1e-12).all(), (
                f"CDFs cross between candidate {i} and {j}: "
                f"cdf[{i}]={cdf[i].tolist()}, cdf[{j}]={cdf[j].tolist()}"
            )

    y_best = 3.5
    pi_vals = bar_distribution_pi(dist, y_best)
    ei_vals = bar_distribution_ei(dist, y_best)

    # Both must be strictly decreasing in k (candidate 0 most improving),
    # so ties can't hide a ranking disagreement.
    assert (pi_vals[:-1] > pi_vals[1:]).all(), pi_vals
    assert (ei_vals[:-1] > ei_vals[1:]).all(), ei_vals
    assert torch.equal(torch.argsort(pi_vals), torch.argsort(ei_vals)), (
        f"pi_vals={pi_vals.tolist()}, ei_vals={ei_vals.tolist()}"
    )


# ---------------------------------------------------------------------------
# Test G -- the dispatch threads the recalibrator
# ---------------------------------------------------------------------------


class _StubBarSurrogate:
    """A minimal BaseSurrogate that returns a bar predictive without needing
    the TabPFN weights or a GPU. fit() is a no-op; predict_distribution()
    returns a fixed-shape uniform bar over a shared border grid, one row per
    candidate, regardless of X's actual values."""

    def __init__(self, n_bins: int = 20, lo: float = -3.0, hi: float = 3.0) -> None:
        self.n_bins = n_bins
        self.lo = lo
        self.hi = hi

    def fit(self, X, y, cat_dims=None, cat_cardinalities=None, int_dims=None, int_cardinalities=None):
        pass

    def predict(self, X):
        m = X.shape[0]
        return torch.zeros(m, dtype=torch.float64), torch.ones(m, dtype=torch.float64)

    def predict_distribution(self, X):
        m = X.shape[0]
        borders = torch.linspace(self.lo, self.hi, self.n_bins + 1, dtype=torch.float64)
        probs = torch.ones(m, self.n_bins, dtype=torch.float64) / self.n_bins
        return _Dist(borders, probs)


def _make_search_space():
    from mvbo.utils.search_space import MixedVariableSearchSpace, VariableDef

    return MixedVariableSearchSpace(
        variables=[
            VariableDef("x1", "continuous", bounds=(0.0, 1.0)),
            VariableDef("x2", "continuous", bounds=(0.0, 1.0)),
        ]
    )


def test_pi_dispatch_threads_recalibrator(monkeypatch):
    """The unit-level version of the section-3c hazard, and the one test
    that must not be dropped: run a real BayesianOptimizationLoop with
    acquisition="pi" and recalibrator_name="isotonic", and assert the
    acquisition object the loop's dispatch builds is a
    ProbabilityOfImprovement whose .recalibrator IS the loop's own
    ._recalibrator object (not a copy, not None).

    Runtime construction (not the AST fallback): the stub surrogate above
    needs no GPU or TabPFN weights, so there is no reason to fall back to
    parsing bo_loop.py's source.
    """
    import mvbo.bo_loop as bo_loop_module

    captured: dict[str, ProbabilityOfImprovement] = {}
    orig_cls = bo_loop_module.ProbabilityOfImprovement

    class _CapturingPI(orig_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured["acq"] = self

    monkeypatch.setattr(bo_loop_module, "ProbabilityOfImprovement", _CapturingPI)

    ss = _make_search_space()
    cfg = BOConfig(
        acquisition="pi",
        recalibrator_name="isotonic",
        n_init=3,
        n_iterations=1,
        n_candidates=10,
        candidate_sampler="sobol",
        batch_size=1,
    )
    loop = BayesianOptimizationLoop(_StubBarSurrogate(), ss, lambda x: 0.0, config=cfg)
    loop.run()

    assert "acq" in captured, "ProbabilityOfImprovement was never constructed"
    acq = captured["acq"]
    assert isinstance(acq, orig_cls)
    assert acq.recalibrator is loop._recalibrator
    assert acq.recalibrator is not None


def test_pi_acquisition_name_accepted_and_unknown_still_rejected():
    """BOConfig(acquisition="pi") no longer raises the "Unknown acquisition"
    ValueError at dispatch time, and an unknown name still does."""
    from mvbo.surrogates.gp_surrogate import GPSurrogate

    ss = _make_search_space()

    # "pi" reaches the dispatch without raising (GP has no bar predictive,
    # so ProbabilityOfImprovement.__call__ raises its own NotImplementedError
    # -- which is itself the correct, documented, loud-failure behaviour,
    # not the "Unknown acquisition" ValueError this test guards against).
    cfg_pi = BOConfig(acquisition="pi", n_init=2, n_iterations=1)
    loop_pi = BayesianOptimizationLoop(GPSurrogate(), ss, lambda x: 0.0, config=cfg_pi)
    with pytest.raises(NotImplementedError):
        loop_pi.run()

    # An unknown acquisition name still raises the ValueError, listing 'pi'.
    cfg_bad = BOConfig(acquisition="not_a_real_acquisition", n_init=2, n_iterations=1)
    loop_bad = BayesianOptimizationLoop(GPSurrogate(), ss, lambda x: 0.0, config=cfg_bad)
    with pytest.raises(ValueError, match="Unknown acquisition"):
        loop_bad.run()
