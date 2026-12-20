"""External baseline optimizers sharing the BOResult contract."""

from __future__ import annotations

from .base import BaseBaseline
from .gp_tr_mace_baseline import GPTRMACEBaseline, GPTRMACENSGA2Baseline
from .hebo_baseline import HEBOBaseline
from .hebo_tabpfn_baseline import (
    HEBOTabPFNBaseline,
    HEBOTabPFNDeclBaseline,
    HEBOTabPFNRawBaseline,
    HEBOTabPFNUndeclBaseline,
)
from .hebo_gp_budget_baseline import HEBOGPBudgetBaseline
from .hebo_tabpfn_budget_baseline import HEBOTabPFNBudgetBaseline
from .mcbo_baseline import (
    BODiBaseline,
    CasmopolitanBaseline,
    GPHedGANoTRBaseline,
    GPHedGATRBaseline,
)
from .mvrsm_baseline import MVRSMBaseline
from .optuna_baseline import OptunaTPEBaseline
from .pr_baseline import HEBOWarpedPRBaseline, PRBaseline
from .smac_baseline import SMACBaseline
from .tabpfn_mace_baseline import (
    TabPFNIntTuRBOMACEBaseline,
    TabPFNMarzoukMACEBaseline,
    TabPFNRegimeMACEBaseline,
)
from .tabpfn_nsga2_mace_baseline import TabPFNNSGA2MACEBaseline
from .tabpfn_nsga2_mace_warp_baseline import TabPFNNSGA2MACEWarpBaseline
from .tabpfn_mcbo_baseline import (
    TabPFNCasmoTRBaseline,
    TabPFNGANoTRBaseline,
    TabPFNGATRBaseline,
)
from .turbo_baseline import (
    TuRBOBaseline,
    TuRBOMBaseline,
    TuRBOMEIBaseline,
    TuRBOTabPFNAnisoBaseline,
    TuRBOTabPFNBaseline,
    TuRBOTabPFNCEIBaseline,
    TuRBOTabPFNMBaseline,
    TuRBOTSBaseline,
)
from .turbo_count_variants import TuRBOGPC512Baseline, TuRBOTabPFNC2000Baseline

BASELINE_REGISTRY: dict[str, type[BaseBaseline]] = {
    "smac": SMACBaseline,
    "hebo": HEBOBaseline,
    "hebo_tabpfn": HEBOTabPFNBaseline,
    "hebo_tabpfn_raw": HEBOTabPFNRawBaseline,
    "hebo_tabpfn_undecl": HEBOTabPFNUndeclBaseline,
    "hebo_tabpfn_decl": HEBOTabPFNDeclBaseline,
    "hebo_tabpfn_budget": HEBOTabPFNBudgetBaseline,
    "hebo_gp_budget": HEBOGPBudgetBaseline,
    "optuna_tpe": OptunaTPEBaseline,
    "casmopolitan": CasmopolitanBaseline,
    "bodi": BODiBaseline,
    "mat52_hed_ga_tr": GPHedGATRBaseline,
    "mat52_hed_ga_notr": GPHedGANoTRBaseline,
    "tabpfn_casmo_tr": TabPFNCasmoTRBaseline,
    "tabpfn_ga_tr": TabPFNGATRBaseline,
    "tabpfn_ga_notr": TabPFNGANoTRBaseline,
    "tabpfn_int_turbo_mace": TabPFNIntTuRBOMACEBaseline,
    "tabpfn_marzouk_mace": TabPFNMarzoukMACEBaseline,
    "tabpfn_regime_mace": TabPFNRegimeMACEBaseline,
    "tabpfn_nsga2_mace": TabPFNNSGA2MACEBaseline,
    "tabpfn_nsga2_mace_warp": TabPFNNSGA2MACEWarpBaseline,
    "gp_tr_mace": GPTRMACEBaseline,
    "gp_tr_mace_nsga2": GPTRMACENSGA2Baseline,
    "turbo": TuRBOBaseline,
    "turbo_tabpfn": TuRBOTabPFNBaseline,
    "turbo_tabpfn_aniso": TuRBOTabPFNAnisoBaseline,
    "turbo_tabpfn_cei": TuRBOTabPFNCEIBaseline,
    "turbo_ts": TuRBOTSBaseline,
    "turbo_m": TuRBOMBaseline,
    "turbo_m_ei": TuRBOMEIBaseline,
    "turbo_tabpfn_m": TuRBOTabPFNMBaseline,
    "turbo_tabpfn_c2000": TuRBOTabPFNC2000Baseline,
    "turbo_c512": TuRBOGPC512Baseline,
    "pr": PRBaseline,
    "hebo_pr": HEBOWarpedPRBaseline,
    "mvrsm": MVRSMBaseline,
}


def get_baseline(name: str, **kwargs) -> BaseBaseline:
    if name not in BASELINE_REGISTRY:
        raise ValueError(
            f"Unknown baseline {name!r}. Choose from: {sorted(BASELINE_REGISTRY)}"
        )
    return BASELINE_REGISTRY[name](**kwargs)


def get_surrogate_label(name: str) -> str:
    """Return the wandb `surrogate.name` label for a registered baseline.

    Used by the runner to override the default config field so SMAC, HEBO,
    etc. are not all logged as ``gp``.
    """
    if name not in BASELINE_REGISTRY:
        raise ValueError(
            f"Unknown baseline {name!r}. Choose from: {sorted(BASELINE_REGISTRY)}"
        )
    return BASELINE_REGISTRY[name].surrogate_label or name


__all__ = [
    "BASELINE_REGISTRY",
    "BaseBaseline",
    "BODiBaseline",
    "CasmopolitanBaseline",
    "GPHedGATRBaseline",
    "GPTRMACEBaseline",
    "GPTRMACENSGA2Baseline",
    "GPHedGANoTRBaseline",
    "HEBOBaseline",
    "HEBOTabPFNBaseline",
    "HEBOTabPFNRawBaseline",
    "HEBOTabPFNBudgetBaseline",
    "HEBOWarpedPRBaseline",
    "MVRSMBaseline",
    "OptunaTPEBaseline",
    "PRBaseline",
    "SMACBaseline",
    "TabPFNCasmoTRBaseline",
    "TabPFNGATRBaseline",
    "TabPFNGANoTRBaseline",
    "TabPFNNSGA2MACEBaseline",
    "TabPFNNSGA2MACEWarpBaseline",
    "TuRBOBaseline",
    "TuRBOTabPFNAnisoBaseline",
    "TuRBOTabPFNBaseline",
    "TuRBOTabPFNCEIBaseline",
    "get_baseline",
    "get_surrogate_label",
]
