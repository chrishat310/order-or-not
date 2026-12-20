"""Confinement-at-a-common-candidate-count campaign: two count-variant TuRBO arms.

The fielded TuRBO baselines (`turbo_baseline.py`) draw a DIFFERENT acquisition
candidate pool per surrogate: `TuRBOBaseline._n_candidates_per_iter = 2000`
(GP path) vs `TuRBOTabPFNBaseline._n_candidates_tabpfn = 512` (TabPFN path).
Any GP-vs-TabPFN confinement contrast built from the fielded classes alone
therefore confounds "confined vs plain" with "the pool size changed", and the
size of that confound differs by surrogate (2000->2000 for GP, 2000->512 for
TabPFN).

Campaign of record: all four arms at ONE common
count, 2000 -- plain and confined frozen TabPFN, plain and confined GP. Only
TuRBOTabPFNC2000Baseline is used by it (the fielded GP TuRBO is already at
2000). TuRBOGPC512Baseline was written for a dropped swapped-count design and is
kept, tested and unused.

Each of the two classes below overrides exactly ONE class constant on its
fielded parent (the candidate-pool size) plus the bookkeeping attributes
(`surrogate_label`, `name`) needed to keep it distinct in the registry and in
wandb. Nothing else is touched: TR machinery, acquisition, isotropy and
constraint-awareness are all inherited unchanged, and the FIELDED classes
(`TuRBOBaseline`, `TuRBOTabPFNBaseline`) are not modified by this module.
"""

from __future__ import annotations

from .turbo_baseline import TuRBOBaseline, TuRBOTabPFNBaseline


class TuRBOTabPFNC2000Baseline(TuRBOTabPFNBaseline):
    """turbo_tabpfn with the acquisition pool raised from 512 to 2000.

    Matches the plain frozen-TabPFN arm's pool (`bo.n_candidates=2000`) so the
    confinement contrast on the TabPFN side is not also a pool-size contrast.
    Identical TR machinery, acquisition and isotropy as `turbo_tabpfn`.
    """

    surrogate_label = "turbo_tabpfn_c2000"
    _n_candidates_tabpfn: int = 2000

    @property
    def name(self) -> str:
        return "turbo_tabpfn_c2000"


class TuRBOGPC512Baseline(TuRBOBaseline):
    """turbo (GP) with the acquisition pool lowered from 2000 to 512.

    Matches the plain-GP arm's pool (`bo.n_candidates=512`) so the confinement
    contrast on the GP side is not also a pool-size contrast. Identical TR
    machinery and acquisition as `turbo`.
    """

    surrogate_label = "turbo_gp_c512"
    _n_candidates_per_iter: int = 512

    @property
    def name(self) -> str:
        return "turbo_c512"


__all__ = [
    "TuRBOTabPFNC2000Baseline",
    "TuRBOGPC512Baseline",
]
