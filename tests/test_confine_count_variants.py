"""Tests for the confine-common-count campaign's two count-variant TuRBO arms.

Campaign: a confinement (TuRBO-1) contrast for each surrogate at that
surrogate's OWN plain-arm candidate count (frozen TabPFN at 2000, GP at 512),
so the contrast is not also a pool-size contrast (see
``src/mvbo/baselines/turbo_count_variants.py``).

Three concerns, one per test class below:

(a) Registry shape -- the two new classes are correctly registered, are
    subclasses of the right fielded parent, and the FIELDED classes'
    constants are unchanged (no accidental mutation of a shared class
    attribute via subclassing).
(b) Resolved-config carriage -- Hydra-composing the exact four arm override
    lists the launcher uses shows the intended candidate count in the
    resolved config (``cfg.bo.n_candidates`` for the plain arms,
    ``cfg.optimizer.n_candidates_tr`` for the confined arms), and that the
    fielded ``turbo_tabpfn``/``turbo`` optimizer configs do NOT carry
    ``n_candidates_tr`` (unchanged).
(c) Run-time draw size -- an actual (cheap) run of the GP-side variant draws
    512 Sobol candidates per iteration where the fielded GP arm draws 2000,
    with the run.log attestation line as a positive control. GP-only: no
    TabPFN model weights are needed locally.
"""

from __future__ import annotations

import logging
import os

import pytest

CONFIGS_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "configs")
)

# The four arms' exact override lists, as the launcher's `arm_overrides` will
# emit them (minus the per-run benchmark/seed/budget/logging overrides, which
# the tests append themselves so one arm list serves both the registry test
# and the resolved-config test).
ARM_OVERRIDES = {
    "cc_tabpfn_2000": [
        "optimizer=bo_loop",
        "surrogate.name=tabpfn",
        "surrogate.tabpfn.backend=tabpfn",
        "surrogate.tabpfn.device=cuda",
        "bo.use_bar_ei=true",
        "bo.candidate_sampler=sobol",
        "bo.recalibrator_name=null",
        "bo.n_candidates=2000",
        "+surrogate.label=cc_tabpfn_2000",
    ],
    "cc_turbo_tabpfn_2000": [
        "optimizer=turbo_tabpfn_c2000",
        "+surrogate.label=cc_turbo_tabpfn_2000",
    ],
    "cc_gp_512": [
        "optimizer=bo_loop",
        "surrogate.name=gp",
        "bo.candidate_sampler=sobol",
        "bo.recalibrator_name=null",
        "bo.n_candidates=512",
        "+surrogate.label=cc_gp_512",
    ],
    "cc_turbo_gp_512": [
        "optimizer=turbo_c512",
        "+surrogate.label=cc_turbo_gp_512",
    ],
}

_BENCH_SEED_BUDGET = [
    "benchmark.name=clutch_brake",
    "bo.seed=0",
    "bo.n_init=20",
    "bo.n_iterations=200",
]


# ---------------------------------------------------------------------------
# (a) Registry shape
# ---------------------------------------------------------------------------


def test_registry_keys_resolve():
    from mvbo.baselines import BASELINE_REGISTRY
    from mvbo.baselines.turbo_count_variants import (
        TuRBOGPC512Baseline,
        TuRBOTabPFNC2000Baseline,
    )

    assert BASELINE_REGISTRY["turbo_tabpfn_c2000"] is TuRBOTabPFNC2000Baseline
    assert BASELINE_REGISTRY["turbo_c512"] is TuRBOGPC512Baseline


def test_subclass_relations():
    from mvbo.baselines.turbo_baseline import TuRBOBaseline, TuRBOTabPFNBaseline
    from mvbo.baselines.turbo_count_variants import (
        TuRBOGPC512Baseline,
        TuRBOTabPFNC2000Baseline,
    )

    assert issubclass(TuRBOTabPFNC2000Baseline, TuRBOTabPFNBaseline)
    assert issubclass(TuRBOGPC512Baseline, TuRBOBaseline)
    assert not issubclass(TuRBOGPC512Baseline, TuRBOTabPFNBaseline)


def test_surrogate_kind_and_constants():
    from mvbo.baselines.turbo_count_variants import (
        TuRBOGPC512Baseline,
        TuRBOTabPFNC2000Baseline,
    )

    assert TuRBOTabPFNC2000Baseline.surrogate_kind == "tabpfn"
    assert TuRBOTabPFNC2000Baseline._n_candidates_tabpfn == 2000
    assert TuRBOGPC512Baseline.surrogate_kind == "gp"
    assert TuRBOGPC512Baseline._n_candidates_per_iter == 512


def test_acq_isotropic_constraint_flags_unchanged():
    from mvbo.baselines.turbo_count_variants import (
        TuRBOGPC512Baseline,
        TuRBOTabPFNC2000Baseline,
    )

    for cls in (TuRBOTabPFNC2000Baseline, TuRBOGPC512Baseline):
        assert cls.acq == "ei"
        assert cls.anisotropic is False
        assert cls.constraint_aware is False


def test_fielded_classes_unchanged():
    """Subclassing must not mutate the FIELDED classes' own constants."""
    from mvbo.baselines.turbo_baseline import TuRBOBaseline, TuRBOTabPFNBaseline

    assert TuRBOTabPFNBaseline._n_candidates_tabpfn == 512
    assert TuRBOBaseline._n_candidates_per_iter == 2000


def test_get_surrogate_label():
    from mvbo.baselines import get_surrogate_label

    assert get_surrogate_label("turbo_tabpfn_c2000") == "turbo_tabpfn_c2000"
    assert get_surrogate_label("turbo_c512") == "turbo_gp_c512"


def test_method_registry_contains_both():
    from mvbo.optimizers import METHOD_REGISTRY

    assert "turbo_tabpfn_c2000" in METHOD_REGISTRY
    assert "turbo_c512" in METHOD_REGISTRY


# ---------------------------------------------------------------------------
# (b) Resolved config carries the count
# ---------------------------------------------------------------------------


def _compose(overrides: list[str]):
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=CONFIGS_DIR, version_base="1.3"):
        return compose(config_name="default", overrides=overrides)


def test_resolved_config_plain_tabpfn_arm():
    cfg = _compose(ARM_OVERRIDES["cc_tabpfn_2000"] + _BENCH_SEED_BUDGET)
    assert cfg.bo.n_candidates == 2000


def test_resolved_config_plain_gp_arm():
    cfg = _compose(ARM_OVERRIDES["cc_gp_512"] + _BENCH_SEED_BUDGET)
    assert cfg.bo.n_candidates == 512


def test_resolved_config_confined_arms_carry_n_candidates_tr():
    from mvbo.baselines import BASELINE_REGISTRY

    expected = {"cc_turbo_tabpfn_2000": 2000, "cc_turbo_gp_512": 512}
    attr = {
        "cc_turbo_tabpfn_2000": "_n_candidates_tabpfn",
        "cc_turbo_gp_512": "_n_candidates_per_iter",
    }
    expected_type = {
        "cc_turbo_tabpfn_2000": "turbo_tabpfn_c2000",
        "cc_turbo_gp_512": "turbo_c512",
    }
    for arm, n in expected.items():
        cfg = _compose(ARM_OVERRIDES[arm] + _BENCH_SEED_BUDGET)
        assert cfg.optimizer.type == expected_type[arm]
        assert cfg.optimizer.n_candidates_tr == n
        cls = BASELINE_REGISTRY[cfg.optimizer.type]
        assert getattr(cls, attr[arm]) == n == cfg.optimizer.n_candidates_tr


def test_fielded_optimizer_configs_do_not_carry_n_candidates_tr():
    for opt in ("turbo_tabpfn", "turbo"):
        cfg = _compose([f"optimizer={opt}"])
        assert "n_candidates_tr" not in cfg.optimizer


# ---------------------------------------------------------------------------
# (c) Run-time draw size (GP path only -- no TabPFN weights needed)
# ---------------------------------------------------------------------------


@pytest.fixture()
def tr_draw_sizes(monkeypatch):
    """Record `n` for every SobolEngine.draw called from turbo_baseline.py's
    in-TR candidate generation (`_generate_in_tr` / `_generate_in_tr_tabpfn`),
    while calling the original draw.

    A plain "record every draw" monkeypatch is NOT enough here: botorch's
    ``qLogExpectedImprovement`` draws its own 512-sample QMC base sample
    internally (``botorch/sampling/qmc.py``), and the benchmark's search
    space does an unrelated 256-point Sobol feasibility sample on first
    construction -- both unrelated to the TR pool, and the QMC one
    coincidentally collides with the 512-count arm's own pool size, which
    would silently mask a wrong TR pool via the unrelated library call. Only
    draws whose caller frame is ``turbo_baseline.py``'s in-TR generator are
    the pool this campaign is about.
    """
    import traceback

    from torch.quasirandom import SobolEngine

    sizes: list[int] = []
    original_draw = SobolEngine.draw

    def _wrapped(self, n=1, *args, **kwargs):
        caller = traceback.extract_stack()[-2]
        if caller.filename.endswith("turbo_baseline.py") and caller.name in (
            "_generate_in_tr",
            "_generate_in_tr_tabpfn",
        ):
            sizes.append(n)
        return original_draw(self, n, *args, **kwargs)

    monkeypatch.setattr(SobolEngine, "draw", _wrapped)
    return sizes


def test_gp_c512_draws_512_and_fielded_gp_draws_2000(tr_draw_sizes, caplog):
    from mvbo.baselines.turbo_baseline import TuRBOBaseline
    from mvbo.baselines.turbo_count_variants import TuRBOGPC512Baseline
    from mvbo.benchmarks.benchmark_registry import get_benchmark

    bench = get_benchmark("pressure_vessel")

    with caplog.at_level(logging.INFO, logger="mvbo.baselines.turbo_baseline"):
        variant = TuRBOGPC512Baseline(
            search_space=bench.search_space,
            objective_fn=bench,
            n_init=5,
            n_iterations=1,
            seed=0,
            wandb_run=None,
            optimal_value=None,
        )
        variant.run()

    # Exactly one in-TR draw (n_iterations=1), of the variant's own pool.
    assert tr_draw_sizes == [512]
    assert any(
        "effective acquisition candidate pool: 512 (surrogate_kind=gp)" in rec.message
        for rec in caplog.records
    )

    tr_draw_sizes.clear()
    caplog.clear()

    with caplog.at_level(logging.INFO, logger="mvbo.baselines.turbo_baseline"):
        fielded = TuRBOBaseline(
            search_space=bench.search_space,
            objective_fn=bench,
            n_init=5,
            n_iterations=1,
            seed=0,
            wandb_run=None,
            optimal_value=None,
        )
        fielded.run()

    assert tr_draw_sizes == [2000]
    assert any(
        "effective acquisition candidate pool: 2000 (surrogate_kind=gp)" in rec.message
        for rec in caplog.records
    )
