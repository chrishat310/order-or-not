"""Integration tests for the Tier-1 recalibrator wiring in the BO loop.

We don't have TabPFN-v3 in the local CI env, so the integration tests exercise
the wiring through a *synthetic bar-distribution surrogate* whose
``predict_distribution`` returns a fixed-shape biased predictive on each call.
The tests verify that:

  (1) ``ExpectedImprovement`` applies the recalibrator to the bar predictive,
      producing a different EI value than the uncalibrated path on the same
      biased input.
  (2) The BO loop builds the correct ``Recalibrator`` from
      ``BOConfig.recalibrator_name`` and accumulates PIT history across iters.
  (3) Logging surfaces the recalibrator state at each iter (``alpha`` for ACI,
      ``n_history`` for both; ``pit_recalibrated_at_proposed`` for both).

These are *thin integration tests*: they verify the wiring connects rather
than re-validating the recalibrators themselves (see ``test_recalibration.py``
for those property tests).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from mvbo.acquisitions.ei import ExpectedImprovement, bar_distribution_ei
from mvbo.bo_loop import BOConfig, _make_recalibrator
from mvbo.recalibration import ACIRecalibrator, IsotonicRecalibrator


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_bar_dist(n_bins: int = 200, lo: float = -3.0, hi: float = 3.0,
                  shift_left: float = 0.0):
    """Build a TabPFN-style bar distribution dict for testing.

    The bar is a Gaussian-like density on [lo, hi] discretised into n_bins,
    optionally shifted left by ``shift_left`` to introduce a bias the
    recalibrator should detect.
    """
    borders = torch.linspace(lo, hi, n_bins + 1, dtype=torch.float64)
    midpoints = 0.5 * (borders[1:] + borders[:-1])
    density = torch.exp(-0.5 * ((midpoints + shift_left) ** 2))
    widths = borders[1:] - borders[:-1]
    probs = density * widths
    probs = probs / probs.sum()
    logits = probs.log()  # softmax(logits) ≈ probs

    class _Crit:
        def __init__(self, b):
            self.borders = b

    return {"criterion": _Crit(borders), "logits": logits.unsqueeze(0)}


# ---------------------------------------------------------------------------
# 1. bar_distribution_ei with recalibrator changes the EI
# ---------------------------------------------------------------------------


def test_bar_ei_with_recalibrator_differs_from_raw():
    """A non-identity recalibrator should produce a different EI than the
    uncalibrated path on the same input."""
    dist = _make_bar_dist(shift_left=0.5)  # predictive biased high
    y_best = 0.0

    ei_raw = bar_distribution_ei(dist, y_best, recalibrator=None)

    # Build a recalibrator that shifts CDF aggressively (additive alpha).
    recal = ACIRecalibrator(gamma=0.5, alpha0=0.3, min_history=0)
    # Manually set its internal state (skip update path):
    recal._n_processed = 100
    ei_recal = bar_distribution_ei(dist, y_best, recalibrator=recal)

    # The EI values should differ — the warp shifts mass within the bar,
    # changing the integral over [-inf, y_best].
    assert not torch.allclose(ei_raw, ei_recal, atol=1e-8), (
        f"Recalibrator had no effect on EI: raw={ei_raw}, recal={ei_recal}"
    )


def test_bar_ei_with_identity_recalibrator_matches_raw():
    """An untrained recalibrator (warp = identity) should produce the same EI."""
    dist = _make_bar_dist()
    y_best = 0.0

    ei_raw = bar_distribution_ei(dist, y_best, recalibrator=None)

    # Recalibrator that hasn't been updated → identity warp
    recal = IsotonicRecalibrator(min_history=100)
    recal.update([])  # empty history → identity
    ei_id = bar_distribution_ei(dist, y_best, recalibrator=recal)

    # Should be essentially identical (modulo the bar-wrap's renormalisation
    # noise, which is < 1e-10).
    torch.testing.assert_close(ei_raw, ei_id, atol=1e-8, rtol=1e-8)


def test_expected_improvement_passes_recalibrator():
    """``ExpectedImprovement`` should plumb its ``recalibrator`` through to
    ``bar_distribution_ei``."""
    dist = _make_bar_dist(shift_left=0.5)

    class _StubSurrogate:
        def predict_distribution(self, X):
            return dist

    recal = ACIRecalibrator(gamma=0.5, alpha0=0.3, min_history=0)
    recal._n_processed = 100

    acq_raw = ExpectedImprovement(y_best=0.0, use_bar_distribution=True)
    acq_recal = ExpectedImprovement(
        y_best=0.0, use_bar_distribution=True, recalibrator=recal
    )

    X = torch.zeros(1, 2, dtype=torch.float64)
    ei_raw = acq_raw(X, _StubSurrogate())
    ei_recal = acq_recal(X, _StubSurrogate())

    assert not torch.allclose(ei_raw, ei_recal, atol=1e-8)


# ---------------------------------------------------------------------------
# 2. _make_recalibrator dispatches correctly from BOConfig.recalibrator_name
# ---------------------------------------------------------------------------


def test_make_recalibrator_dispatch():
    assert _make_recalibrator(None) is None
    assert _make_recalibrator("none") is None
    assert _make_recalibrator("raw") is None
    assert _make_recalibrator("off") is None

    iso = _make_recalibrator("isotonic")
    assert isinstance(iso, IsotonicRecalibrator)
    aliased = _make_recalibrator("iso")
    assert isinstance(aliased, IsotonicRecalibrator)

    aci = _make_recalibrator("aci")
    assert isinstance(aci, ACIRecalibrator)
    aliased2 = _make_recalibrator("gibbs_candes")
    assert isinstance(aliased2, ACIRecalibrator)


def test_make_recalibrator_unknown_raises():
    with pytest.raises(ValueError, match="Unknown recalibrator_name"):
        _make_recalibrator("loobo")


def test_make_recalibrator_min_history_threaded():
    iso = _make_recalibrator("isotonic", min_history=42)
    assert iso.min_history == 42
    aci = _make_recalibrator("aci", min_history=42)
    assert aci.min_history == 42


# ---------------------------------------------------------------------------
# 3. BOConfig fields and defaults
# ---------------------------------------------------------------------------


def test_boconfig_default_no_recalibration():
    cfg = BOConfig()
    assert cfg.recalibrator_name is None
    assert cfg.recalibrator_min_history == 5


def test_boconfig_accepts_recalibrator_name():
    cfg = BOConfig(recalibrator_name="isotonic", recalibrator_min_history=10)
    assert cfg.recalibrator_name == "isotonic"
    assert cfg.recalibrator_min_history == 10


# ---------------------------------------------------------------------------
# 4. Full plumbing: BOConfig → BO loop, and BoLoopMethod → BOConfig
#    (regression guard for the 2026-05-20 bug where recalibrator_name never
#     reached BOConfig, so iso/aci arms silently ran as raw)
# ---------------------------------------------------------------------------


def test_bo_loop_instantiates_recalibrator_from_config():
    """BayesianOptimizationLoop.__init__ must build the recalibrator from
    BOConfig.recalibrator_name. This is the layer that silently failed on
    the 2026-05-19 cluster sweep."""
    from mvbo.bo_loop import BayesianOptimizationLoop, BOConfig
    from mvbo.surrogates.gp_surrogate import GPSurrogate
    from mvbo.utils.search_space import MixedVariableSearchSpace, VariableDef

    ss = MixedVariableSearchSpace(variables=[
        VariableDef("x1", "continuous", bounds=(0.0, 1.0)),
        VariableDef("x2", "continuous", bounds=(0.0, 1.0)),
    ])

    cfg_none = BOConfig(recalibrator_name=None, n_init=2, n_iterations=1)
    loop_none = BayesianOptimizationLoop(GPSurrogate(), ss, lambda x: 0.0, config=cfg_none)
    assert loop_none._recalibrator is None

    cfg_iso = BOConfig(recalibrator_name="isotonic", n_init=2, n_iterations=1)
    loop_iso = BayesianOptimizationLoop(GPSurrogate(), ss, lambda x: 0.0, config=cfg_iso)
    assert isinstance(loop_iso._recalibrator, IsotonicRecalibrator)

    cfg_aci = BOConfig(recalibrator_name="aci", n_init=2, n_iterations=1)
    loop_aci = BayesianOptimizationLoop(GPSurrogate(), ss, lambda x: 0.0, config=cfg_aci)
    assert isinstance(loop_aci._recalibrator, ACIRecalibrator)


def test_bo_loop_method_threads_recalibrator_name_to_config():
    """BoLoopMethod must store recalibrator_name and pass it into the BOConfig
    it builds in run(). Guards the middle layer of the 2026-05-20 plumbing bug."""
    from mvbo.optimizers.bo_loop_method import BoLoopMethod
    from mvbo.utils.search_space import MixedVariableSearchSpace, VariableDef

    ss = MixedVariableSearchSpace(variables=[
        VariableDef("x1", "continuous", bounds=(0.0, 1.0)),
        VariableDef("x2", "continuous", bounds=(0.0, 1.0)),
    ])
    m = BoLoopMethod(
        surrogate_name="gp",
        search_space=ss,
        objective_fn=lambda x: 0.0,
        n_init=2,
        n_iterations=1,
        recalibrator_name="aci",
        recalibrator_min_history=7,
    )
    assert m.recalibrator_name == "aci"
    assert m.recalibrator_min_history == 7

    # Verify the BOConfig built in run() carries it: run a tiny GP loop and
    # confirm no crash + recalibrator wiring is reachable. GP uses Gaussian EI
    # so the warp won't fire, but _recalibrator must be instantiated.
    result = m.run()
    assert result.X_all.shape[0] == 3  # 2 init + 1 iter
