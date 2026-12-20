"""Acquisition-budget cut on HEBO's machinery: ``hebo_tabpfn_budget``.

## The question

`hebo_tabpfn` tops the ordinal-plus-continuous engineering tier (0.774 population-average
success, +0.161 over `hebo_gp` at P=0.999, +0.099 over our own best stack at P=0.980).
It also costs a median **113.1 s/iter** against `hebo_gp`'s 2.1 and `tabpfn_nsga2_mace`'s
16.4 -- all three measured on the same `baseline` instrument, 8-cell tier, 80 runs each.
A 6.3 h median run for the arm that wins is the whole cost argument in one number.

This arm asks whether that price is INHERENT to HEBO-machinery-on-a-frozen-model, or
merely the budget it happens to ship with.

## Why a budget cut and not a trust region

The intuition to test here was "add a trust region and the cost comes down". It does not
apply, for a structural reason worth stating in the file rather than in a log:

  * **HEBO has no trust region.** `HEBO.suggest` builds `EvolutionOpt(self.space, ...)`
    over the FULL design space every iteration. There is no `_IntTR.length` to shrink and
    nothing for a coupling law to key off. `tabpfn_nsga2_mace_trbudget`'s sqrt law is
    therefore not portable to this arm: its input does not exist here.
  * **Adding one would destroy what makes this arm worth having.** `hebo_tabpfn`'s value
    is that it changes exactly ONE thing against `hebo_gp` (the model). Grafting a TR in
    makes it a third stack, and the single-factor reading -- the gap
    `06_exp3_dropin`:57 says we cannot otherwise close -- goes with it.
  * **A TR would not obviously cut cost anyway.** It changes WHERE candidates are drawn,
    not HOW MANY get scored. Cost here is sequential batched forward passes, and the
    corpus has never once shown a separable TR effect on the frozen model
    (trust region +0.037 P=0.756; MACE+int/Hamming TR
    -0.049; active-subspace TR -0.049; regime router -0.012).

So the knob that can actually move wall-clock without changing the arm's identity is the
inner optimizer's budget.

## Generations, not population

Same reasoning as `tabpfn_nsga2_mace_trbudget`, and it holds here for the same mechanical
reason: one generation is ONE batched scoring call over the whole population, so `iters`
sets the number of SEQUENTIAL round-trips while `pop` rides inside a single batched pass.
Halving `pop` saves close to nothing; halving `iters` halves the iteration. Only `iters`
is cut. `pop` stays at HEBO's 100 so the per-generation search is untouched.

## Why 25

`tabpfn_nsga2_mace_trbudget`'s docstring fixes 25 generations as the level its sqrt law
reaches after four TR halvings -- the point chosen there so that a quality loss "is more
likely to be a real effect than an artefact of under-search". Reusing that number makes
the two budget probes read on a common scale instead of two arbitrary ones. It is a 4x
cut in sequential passes.

Override with `MVBO_HEBO_ACQ_GENS` if a different level is wanted; the value used is
logged and recorded on the result, never inferred from the arm name.

## What the readings mean

  * `hebo_tabpfn_budget - hebo_tabpfn` near zero  -> the 113 s/iter is STRUCTURAL. The
    arm's win survives at a quarter of the search effort and the cost argument in the
    paper changes shape.
  * clearly negative -> the budget is load-bearing; HEBO's win is bought with compute,
    which is itself a publishable statement about the amortization tax.

Read a null against the tier's resolution (~+/-0.11 at 8 cells): an interval covering zero
is not evidence of no effect, only that this suite cannot see one (`sec:app-neff`).

## Implementation note

HEBO 0.3.6 hardcodes `pop=100, iters=100` inside `HEBO.suggest` (hebo/optimizers/hebo.py:165)
and exposes no seam for either. The budget is therefore applied by rebinding `EvolutionOpt`
in that module's namespace for the duration of the run -- the same technique, and the same
module, as `hebo_baseline._install_model_recorder`. The patch is restored in a `finally`,
so an exception cannot leak a reduced budget into a later arm sharing the process. The
parent class is untouched, so `hebo_tabpfn` stays bit-identical and remains the comparator.
"""

from __future__ import annotations

import contextlib
import logging
import os
from typing import ClassVar

from .hebo_tabpfn_baseline import HEBOTabPFNBaseline

_logger = logging.getLogger(__name__)

DEFAULT_ACQ_GENS = 25          # see "Why 25" above
HEBO_STOCK_GENS = 100          # hebo/optimizers/hebo.py:165, for the log line


@contextlib.contextmanager
def _acq_generation_budget(iters: int):
    """Force ``EvolutionOpt(..., iters=iters)`` inside ``HEBO.suggest``.

    Rebinding the NAME in `hebo.optimizers.hebo` rather than editing the class means
    only calls made through that module are affected, and `pop`/`es`/`verbose` reach
    EvolutionOpt exactly as HEBO passed them.
    """
    import hebo.optimizers.hebo as _hebo_mod  # type: ignore[import-not-found]

    original = _hebo_mod.EvolutionOpt

    def _budgeted(*args, **kwargs):
        kwargs["iters"] = iters
        return original(*args, **kwargs)

    _hebo_mod.EvolutionOpt = _budgeted
    _logger.info(
        "hebo_tabpfn_budget: NSGA-II generations %d -> %d (pop untouched)",
        HEBO_STOCK_GENS, iters,
    )
    try:
        yield
    finally:
        _hebo_mod.EvolutionOpt = original


class HEBOTabPFNBudgetBaseline(HEBOTabPFNBaseline):
    """:class:`HEBOTabPFNBaseline` with the inner NSGA-II generation budget cut."""

    surrogate_label = "hebo_tabpfn_budget"
    acq_gens: ClassVar[int] = DEFAULT_ACQ_GENS

    @property
    def name(self) -> str:
        return "hebo_tabpfn_budget"

    def _resolved_acq_gens(self) -> int:
        raw = os.environ.get("MVBO_HEBO_ACQ_GENS")
        if raw is None:
            return int(self.acq_gens)
        gens = int(raw)
        if gens < 1:
            raise ValueError(f"MVBO_HEBO_ACQ_GENS must be >= 1, got {gens!r}")
        return gens

    def run(self):
        gens = self._resolved_acq_gens()
        with _acq_generation_budget(gens):
            result = super().run()
        # Record the budget actually used. The arm name does not carry it, so without
        # this a re-run at a different level would be indistinguishable in the corpus.
        with contextlib.suppress(Exception):
            if self.wandb_run is not None:
                self.wandb_run.summary["hebo_acq_gens"] = float(gens)
        return result


__all__ = ["HEBOTabPFNBudgetBaseline", "DEFAULT_ACQ_GENS"]
