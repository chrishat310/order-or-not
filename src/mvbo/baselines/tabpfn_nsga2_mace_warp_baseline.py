"""``tabpfn_nsga2_mace`` with HEBO's target power-transform grafted on.

## Why this arm exists

The run ledger leaves one number unattributed. ``hebo_tabpfn`` beats
``tabpfn_nsga2_mace`` by +0.0992 [+0.0000, +0.191] P=0.975 on the 8-cell ordinal
engineering tier, and by nothing at all on the 15-cell bbob control
(-0.0129, P=0.361). The two arms differ in THREE places at once:

  1. the trust region      (int/Hamming TR   -> none)
  2. the target scale      (standardise only -> Box-Cox / Yeo-Johnson power transform)
  3. the MACE readout      (bar-quantile     -> first two moments, Gaussian closed form)

so the residual has three candidate causes and one number. It is NOT inner-optimizer
effort: cutting HEBO's generations 100 -> 25 costs -0.011 [-0.101, +0.079] P=0.408.

This arm isolates (2). It is the cheapest of the three to build -- one method
override against a library patch -- and it carries the strongest mechanism:

    A GP refits its outputscale by marginal likelihood at every iteration, so it
    absorbs a skewed or heavy-tailed objective by itself. A FROZEN PFN cannot adapt
    anything; the shape of ``y`` it is handed is the shape it must work with. Warping
    the target is therefore the only lever that exists on a frozen model's view of the
    objective, and it should be worth MORE to the frozen model than to the GP.

That mechanism predicts an engineering-only effect -- engineering objectives are
skewed and heavy-tailed, bbob's are already well-shaped -- which is the pattern the
residual actually shows. The bbob control column is what makes this a test rather
than a story, so the arm must run on BOTH tiers.

Note the tension the test has to survive: the same ledger's double difference says
HEBO's stack is worth about the same to a frozen FM (+0.2224) as to a GP (+0.1993),
gap +0.0231 on eng and -0.0059 on bbob. If the warp were a large FM-specific effect,
that gap should not be ~0. A null here is therefore a live outcome, not a formality.

## What changes, and what provably does not

``_standardize_guard`` is the ONLY override. The parent's ``run()`` -- NSGA-II pool,
int/Hamming TR, bar-quantile MACE, kappa schedule, logging -- is inherited verbatim,
so this is single-factor by construction in the same way ``hebo_tabpfn`` is
(subclass ``HEBOBaseline``, override nothing but ``model_name``).

Three invariants survive because every power transform here is **monotone increasing**:

* ``run()`` picks the TR centre with ``np.argmax(g)`` on the RAW ``g``. Monotone =>
  same argmax => the incumbent is the same design point as in the unwarped arm.
* The parent guard asserts that the max of its input maps to ``best_f``. Monotone =>
  the assert still holds, and the MACE incumbent target stays in the same space as
  the fit targets, which is the whole point of that guard.
* ``y_vals``, ``y_best`` and the returned ``BOResult`` are raw throughout. The warp
  touches only what the surrogate regresses on. Regret is measured in the original
  objective and is directly comparable to every other arm.

## Deviation from HEBO, stated rather than hidden

HEBO warps its own MINIMISATION target: ``power_transform(y / y.std(), ...)`` at
``hebo/optimizers/hebo.py:129-133``. This repo's MACE arms fit on the MAXIMISATION
target ``g = -y``. Yeo-Johnson is piecewise in the sign of its argument and is NOT
symmetric under negation, so warping ``g`` is not bit-identical to warping ``y`` and
negating.

Warping ``g`` is the right choice anyway: the claim under test is "does
pre-conditioning the regression target's shape help a frozen PFN", and ``g`` is the
regression target. Faithfulness to HEBO's orientation would serve a different claim
(a bit-exact graft) that no result here depends on. Do not quietly re-describe this
arm as "HEBO's warp"; it is a target power-transform in HEBO's manner.

Method selection follows HEBO's own rule -- Box-Cox where the input is strictly
positive, Yeo-Johnson otherwise -- so the branch logic is borrowed even though the
orientation is not. Because ``g = -y`` straddles zero for essentially every cell in
the suite, Yeo-Johnson is the branch that will actually run almost everywhere.

## Refit cadence

``power_transform`` re-estimates lambda by maximum likelihood on the CURRENT data at
every BO iteration, because the override sits inside the parent's loop. That matches
HEBO, which recomputes its transform inside every ``suggest()``. It also means lambda
is a moving target across iterations; that is intended, not a bug -- the surrogate is
refit from scratch each iteration regardless.

## Cost

Identical to ``tabpfn_nsga2_mace``. ``power_transform`` on <=220 points is
microseconds against ~100 sequential batched TabPFN forward passes per iteration.
This arm inherits that NSGA-II cost, which is the expensive part and the reason the
parent shipped as a pilot.
"""

from __future__ import annotations

import logging

import numpy as np

from .tabpfn_mace_baseline import _TabPFNMACEBaseline
from .tabpfn_nsga2_mace_baseline import TabPFNNSGA2MACEBaseline

_logger = logging.getLogger(__name__)

_WARP_FAILED_WARNED = False  # warn once per process; a per-iteration warning floods slurm


def _target_warp(g: np.ndarray) -> np.ndarray:
    """Power-transform the maximisation target in HEBO's manner.

    Mirrors ``hebo/optimizers/hebo.py:129-133``: scale by the standard deviation,
    then Box-Cox if the scaled input is strictly positive and Yeo-Johnson otherwise,
    with Yeo-Johnson as the fallback when Box-Cox raises.

    ``standardize=False`` is deliberate. HEBO leaves sklearn's default
    (``standardize=True``) on, but here the parent ``_standardize_guard`` standardises
    immediately afterwards and derives ``best_f`` from that same vector. Letting
    sklearn standardise first would be a harmless no-op numerically while making the
    guard's invariant harder to reason about, so the scaling is left to the guard that
    asserts on it.

    Degrades to the identity -- never raises -- on the cases that can legitimately
    occur mid-run: fewer than 2 points, a constant or non-finite objective, a
    non-finite transform result, or a transform that collapses the spread to zero.
    An arm that dies at iteration 140 of 200 costs more than one that silently runs
    an iteration unwarped, and the fallback is logged.
    """
    global _WARP_FAILED_WARNED
    from sklearn.preprocessing import power_transform

    g = np.asarray(g, dtype=np.float64).ravel()
    if g.size < 2:
        return g
    sd = float(g.std())
    if not np.isfinite(sd) or sd <= 0.0:
        return g

    gz = (g / sd).reshape(-1, 1)
    out = None
    try:
        method = "box-cox" if bool(np.all(gz > 0.0)) else "yeo-johnson"
        out = power_transform(gz, method=method, standardize=False)
    except Exception:  # noqa: BLE001 -- Box-Cox is the only branch that can raise here
        try:
            out = power_transform(gz, method="yeo-johnson", standardize=False)
        except Exception as exc:  # noqa: BLE001 -- degrade to identity, see docstring
            if not _WARP_FAILED_WARNED:
                _logger.warning(
                    "target warp failed, running this iteration UNWARPED (first "
                    "occurrence; subsequent failures silent): %s: %s",
                    type(exc).__name__, exc,
                )
                _WARP_FAILED_WARNED = True
            return g

    out = np.asarray(out, dtype=np.float64).ravel()
    if not np.all(np.isfinite(out)) or float(out.std()) <= 0.0:
        if not _WARP_FAILED_WARNED:
            _logger.warning(
                "target warp produced a degenerate result (non-finite or zero "
                "spread); running this iteration UNWARPED (first occurrence).",
            )
            _WARP_FAILED_WARNED = True
        return g
    return out


class TabPFNNSGA2MACEWarpBaseline(TabPFNNSGA2MACEBaseline):
    """``tabpfn_nsga2_mace`` + a target power-transform. Single-factor by construction.

    Overrides ``_standardize_guard`` and nothing else, so every other component --
    surrogate, bar-quantile MACE, int/Hamming trust region, NSGA-II maximiser at
    pop=100/gen=100 -- is the parent's code path unchanged.
    """

    surrogate_label = "tabpfn_nsga2_mace_warp"

    @property
    def name(self) -> str:
        return "tabpfn_nsga2_mace_warp"

    @staticmethod
    def _standardize_guard(g_raw: np.ndarray) -> tuple[np.ndarray, float]:
        """Warp first, then hand off to the parent guard verbatim.

        Delegating rather than reimplementing keeps the parent's normalisation
        assert -- the invariant that the MACE incumbent and the fit targets live in
        the same space -- as the single definition, and it still fires here because
        the warp is monotone.
        """
        return _TabPFNMACEBaseline._standardize_guard(_target_warp(g_raw))
