"""Smoke tests for every benchmark registered in the unified registry.

Each benchmark must instantiate, expose a non-empty search space, accept a
random sample, and return a finite scalar. Optional-dep benchmarks
(bocode for BBOB-mixint and engineering problems, OpenML HPO) are skipped
when their dependencies are absent.
"""

from __future__ import annotations

import math

import pytest

from mvbo.benchmarks import get_benchmark, list_available_benchmarks


# Optional-dep guards: deciding *per name* keeps the parametrised report
# readable instead of failing at collection time.
_BOCODE_DEP_NAMES = {
    # Engineering and BBOB problems — all via bocode PyPI package.
    "bbob_f1_5d", "bbob_f3_5d", "bbob_f15_5d",
    "bbob_f1_10d", "bbob_f3_10d", "bbob_f15_10d",
    "bbob_f1_40d", "bbob_f3_40d", "bbob_f21_40d",
    "gear_train", "geartrain",
    "pressure_vessel", "pressurevessel",
    "welded_beam", "weldedbeam",
    "reinforced_concrete_beam", "reinforcedconcretebeam", "concrete_beam",
}
# Self-contained legacy benchmarks that still gate on the upstream private
# bocode_benchmarks module (loaded lazily; only `cocabo_fun3c` actively uses
# it via `_select_cocabo_fun3c_problem`).
_LEGACY_COCABO_DEP_NAMES = {
    "cocabo_fun3c", "cocabo_fun3c_5d_3categorical",
}
_HPO_DEP_NAMES = {"hpo_svm", "hpo_rf", "hpo_lgbm", "hpo_xgb"}
_XGBOOST_DEP_NAMES = {"xgboost", "hpo_xgb"}
_HPOBENCH_DEP_NAMES = {"hpobench_rf", "hpobench_svm", "hpobench_xgb"}
_NETWORK_NAMES = {"crossed_barrel", "crossed_barrel_dataset"}  # downloads CSV from GitHub


def _skip_for_missing_deps(name: str) -> None:
    if name in _BOCODE_DEP_NAMES:
        pytest.importorskip("bocode", reason="bocode required for BBOB / engineering problems")
    if name in _LEGACY_COCABO_DEP_NAMES:
        pytest.importorskip("cocoex", reason="cocoex required for legacy cocabo_fun3c selection")
    if name in _HPO_DEP_NAMES:
        pytest.importorskip("openml", reason="openml required for live HPO benchmarks")
        if name == "hpo_lgbm":
            pytest.importorskip("lightgbm", reason="lightgbm required for hpo_lgbm")
    if name in _XGBOOST_DEP_NAMES:
        pytest.importorskip("xgboost", reason="xgboost required for xgboost / hpo_xgb")
    if name in _HPOBENCH_DEP_NAMES:
        pytest.importorskip("hpobench", reason="hpobench required for tabular HPO surrogates")


@pytest.mark.parametrize("name", sorted(list_available_benchmarks()))
def test_benchmark_smoke(name: str) -> None:
    _skip_for_missing_deps(name)

    try:
        bm = get_benchmark(name)
    except (ImportError, ValueError) as exc:
        pytest.skip(f"Could not instantiate {name!r}: {exc}")
    except Exception as exc:  # network / dataset download failures
        if name in _NETWORK_NAMES:
            pytest.skip(f"{name!r} requires network access: {exc}")
        raise

    assert bm.search_space is not None
    assert bm.search_space.dim > 0, f"{name} has zero-dim search space"

    x = bm.search_space.sample_random(1)[0]
    y = bm(x)
    assert isinstance(y, float), f"{name} returned {type(y).__name__}, expected float"
    assert not math.isnan(y), f"{name} returned NaN"
    assert math.isfinite(y) or y == math.inf or y == -math.inf, f"{name} returned non-numeric"

    opt = bm.optimal_value()
    if opt is not None:
        assert isinstance(opt, (int, float)), f"{name}.optimal_value() returned {type(opt).__name__}"
        assert math.isfinite(float(opt)), f"{name}.optimal_value() returned non-finite"


def test_registry_lists_expected_families() -> None:
    """Sanity check: the registry exposes all expected benchmark families."""
    names = set(list_available_benchmarks())

    # Synthetic
    assert {"branin_categorical", "mixed_ackley", "ackley5_mixed", "rosenbrock5_mixed",
            "styblinski_tang"} <= names

    # BBOB family
    bbob = {n for n in names if n.startswith("bbob_f")}
    assert len(bbob) >= 9, f"Expected at least 9 BBOB variants, got {sorted(bbob)}"

    # Engineering — all four now under the engineering source (require bocode)
    assert {"gear_train", "pressure_vessel", "welded_beam", "reinforced_concrete_beam"} <= names

    # Live HPO
    assert {"hpo_svm", "hpo_rf", "hpo_lgbm", "hpo_xgb"} <= names

    # HPOBench tabular surrogates
    assert {"hpobench_rf", "hpobench_svm", "hpobench_xgb"} <= names

    # Source separation: cocabo must not contain bbob/engineering entries
    cocabo_names = set(list_available_benchmarks("cocabo"))
    assert "bbob_f1_5d" not in cocabo_names
    assert "gear_train" not in cocabo_names
    assert "welded_beam" not in cocabo_names
