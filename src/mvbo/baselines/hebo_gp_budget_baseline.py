"""HEBO on its OWN GP with the inner NSGA-II generation budget cut -- the GP-side control.

WHY THIS ARM EXISTS. `hebo_tabpfn_budget_g4` showed that cutting HEBO's inner evolutionary
search 100 -> 4 generations costs the FROZEN MODEL nothing measurable (+0.0130
[-0.0778,+0.1072] on the 8-cell OPC tier) while the arm still beats `hebo_gp` by +0.1624.
That was read as "the inner search is not load-bearing on a frozen FM".

**That reading is unsupported without this arm.** If a GP loses nothing from the same cut,
the finding is about the PROBLEM -- 3-10 design variables, median 4, where a 100-member
population already blankets the space -- and says nothing about the surrogate. Only the
paired cut, same knob on both surrogates, separates the two explanations:

    hebo_tabpfn_budget_g4 - hebo_tabpfn   +0.0130 [-0.078,+0.107]   measured, not separable
    hebo_gp_budget_g4     - hebo_gp             ?                   THIS ARM

A separable drop here => the cut is surrogate-specific and the frozen model tolerates a
coarse acquisition search that a GP does not. A null here => it is dimensionality, and the
"inner search is not load-bearing" claim belongs to the suite rather than to TabPFN.

The one existing hint leans toward surrogate-specific and is NOT conclusive: the GP-side
chain's `[3] maximiser BUDGET (matched vs full)` reads -0.0994 [-0.203,+0.004] -- costly, but
the interval touches zero and it is a different cut (matched candidate budget, not a
generation clamp).

SINGLE DEVIATION. This subclasses `HEBOBaseline` -- HEBO's stock warped GP -- and changes
exactly one thing, the same `iters` clamp `hebo_tabpfn_budget_baseline` applies. Nothing about
the surrogate, the warp, MACE, or the loop moves, so the paired difference against `hebo_gp`
is attributable to the generation budget alone.

LABEL AND VERIFICATION. Like the FM side, `surrogate_label` does NOT carry the generation
level, so the corpus cannot distinguish levels on its own. The intended wandb record
(`summary["hebo_acq_gens"]`) is written AFTER `super().run()` finalises the run inside
`contextlib.suppress`, and is therefore silently lost on every run -- verified on all 80
gens=4 FM runs, 0 of which carry the key. The authoritative record is the log line emitted
BEFORE the loop, which `scripts/cache_hebo_gens4.py` harvests from run.log. That line is
emitted here too, with this arm's own prefix.

Usage:
    MVBO_HEBO_ACQ_GENS=4 python scripts/run_experiment.py optimizer=hebo_gp_budget ...
"""

from __future__ import annotations

import contextlib
import logging
import os
from typing import ClassVar

from .hebo_baseline import HEBOBaseline

_logger = logging.getLogger(__name__)

DEFAULT_ACQ_GENS = 25          # matches the FM side, so the two probes read on one scale
HEBO_STOCK_GENS = 100          # hebo/optimizers/hebo.py:165, for the log line


@contextlib.contextmanager
def _acq_generation_budget(iters: int):
    """Force ``EvolutionOpt(..., iters=iters)`` inside ``HEBO.suggest``.

    Identical mechanism to hebo_tabpfn_budget_baseline: rebinding the NAME in
    `hebo.optimizers.hebo` affects only calls made through that module, and
    `pop`/`es`/`verbose` reach EvolutionOpt exactly as HEBO passed them.
    """
    import hebo.optimizers.hebo as _hebo_mod  # type: ignore[import-not-found]

    original = _hebo_mod.EvolutionOpt

    def _budgeted(*args, **kwargs):
        kwargs["iters"] = iters
        return original(*args, **kwargs)

    _hebo_mod.EvolutionOpt = _budgeted
    _logger.info(
        "hebo_gp_budget: NSGA-II generations %d -> %d (pop untouched)",
        HEBO_STOCK_GENS, iters,
    )
    try:
        yield
    finally:
        _hebo_mod.EvolutionOpt = original


class HEBOGPBudgetBaseline(HEBOBaseline):
    """:class:`HEBOBaseline` with the inner NSGA-II generation budget cut. GP-side control."""

    surrogate_label = "hebo_gp_budget"
    acq_gens: ClassVar[int] = DEFAULT_ACQ_GENS

    @property
    def name(self) -> str:
        return "hebo_gp_budget"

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
        with contextlib.suppress(Exception):
            if self.wandb_run is not None:
                self.wandb_run.summary["hebo_acq_gens"] = float(gens)
        return result


__all__ = ["HEBOGPBudgetBaseline", "DEFAULT_ACQ_GENS"]
