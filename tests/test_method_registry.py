"""Method-registry tests — the Layer-1 safety net.

Three responsibilities:

1. **Registry shape.** ``METHOD_REGISTRY`` contains every legacy baseline
   plus ``"bo_loop"``; every entry is a :class:`Method` subclass; the
   frozen pre-registration module paths
   (``mvbo.baselines.pr_baseline.PRBaseline``,
   ``mvbo.analysis.ranking.bootstrap_avg_rank_ci``) remain importable.

2. **bo_loop parity pin.** A tiny ``(BoLoopMethod, branin_categorical, seed=0)``
   cell run end-to-end produces the pinned ``BOResult.best_y``. If the number
   moves, the refactor (or any future change to ``BoLoopMethod`` /
   ``BayesianOptimizationLoop`` / the surrogate stack) has altered behaviour
   on the bo_loop arm of the unified dispatcher — halt and investigate.

3. **Non-bo_loop arm coverage.** Parametrised over HEBO / SMAC / Optuna-TPE
   / TuRBO: skip cleanly when the upstream lib isn't available, otherwise
   run a tiny cell via ``get_method(...)`` and assert Method-portable
   invariants on the result. Each cell can optionally pin ``best_y`` once a
   number has been captured on an environment where the lib is installed
   (the cluster ``mvbo`` env has all four; this venv has none).

Pins are intentionally **post-refactor** snapshots. They guard against
future drift; they do not validate the refactor itself (that argument is
in ``docs/migration_method_registry.md``: ``BoLoopMethod.run()`` is
constructed to do exactly what the legacy ``if optimizer_type == "bo_loop":``
block in ``scripts/run_experiment.py`` did).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from mvbo.optimizers import METHOD_REGISTRY, Method, get_method


# Map of baseline-method registry key -> upstream-package name that
# ``importorskip`` must find before the cell can run. (For methods whose
# upstream lib is not a pip package, the import path is used instead.)
_BASELINE_UPSTREAM_DEP: dict[str, str] = {
    "hebo":        "hebo",
    "smac":        "smac",
    "optuna_tpe":  "optuna",
    "turbo":       "turbo",
    "casmopolitan": "mcbo",
    "bodi":         "mcbo",
    "mat52_hed_ga_tr": "mcbo",
}


def test_method_registry_contains_bo_loop_and_all_baselines() -> None:
    from mvbo.baselines import BASELINE_REGISTRY

    assert "bo_loop" in METHOD_REGISTRY, "bo_loop must be registered"
    for name in BASELINE_REGISTRY:
        assert name in METHOD_REGISTRY, f"baseline {name!r} missing from METHOD_REGISTRY"


def test_every_registered_method_is_a_method_subclass() -> None:
    for name, cls in METHOD_REGISTRY.items():
        assert issubclass(cls, Method), f"{name!r} -> {cls!r} is not a Method subclass"


def test_frozen_preregistration_paths_still_importable() -> None:
    # docs/comparison_protocol.md was frozen 2026-05-05 referencing these
    # exact module paths. Layer 1 must not break them; Layer 2 (if undertaken)
    # must add re-export shims.
    from mvbo.baselines.pr_baseline import PRBaseline  # noqa: F401
    from mvbo.analysis.ranking import bootstrap_avg_rank_ci  # noqa: F401


def test_bo_loop_method_runs_end_to_end_on_branin_categorical() -> None:
    """Pin BoLoopMethod(gp, branin_categorical, seed=0, 3+3 budget) -> best_y.

    Sanity-checks: result shape, monotone best-value trajectory, integer-dim
    discreteness, categorical-dim range.
    """
    torch.manual_seed(0)
    from mvbo.benchmarks import get_benchmark

    benchmark = get_benchmark("branin_categorical")
    method = get_method(
        "bo_loop",
        search_space=benchmark.search_space,
        objective_fn=benchmark,
        n_init=3,
        n_iterations=3,
        seed=0,
        wandb_run=None,
        optimal_value=None,
        surrogate_name="gp",
        surrogate_kwargs=dict(
            model_type="single_task",
            use_manifold_learning=False,
            manifold_embedding_dim=2,
            embedding_type="deterministic",
            max_embedding_dim=8,
        ),
        acquisition="ei",
        use_bar_ei=False,
        candidate_sampler="sobol",
        n_candidates=200,
        input_transform="normalize",
        output_transform="standardize",
    )
    result = method.run()

    # Pinned on the release tree (the value 5.090823 predated later changes to the
    # initial design); if this changes, the bo_loop path's behaviour drifted.
    EXPECTED_BEST_Y = 12.073751
    assert abs(result.best_y - EXPECTED_BEST_Y) < 1e-4, (
        f"BoLoopMethod parity broken: best_y={result.best_y!r}, "
        f"expected {EXPECTED_BEST_Y!r}"
    )

    # Shape + invariants.
    assert tuple(result.X_all.shape) == (6, benchmark.search_space.dim)
    # `best_values` records the best after init (1 entry) plus one entry per
    # BO iteration → n_iterations + 1 = 4.
    assert len(result.best_values) == 1 + 3
    assert all(
        result.best_values[i] >= result.best_values[i + 1]
        for i in range(len(result.best_values) - 1)
    ), "best_values must be monotone non-increasing"

    # Categorical dims in valid range; integer dims integer-valued.
    for d in benchmark.search_space.categorical_dims:
        n_cats = len(benchmark.search_space.variables[d].categories)
        col = result.X_all[:, d]
        assert (col >= 0).all() and (col <= n_cats - 1).all(), f"cat dim {d} out of range"
    for d in benchmark.search_space.integer_dims:
        col = result.X_all[:, d]
        assert torch.allclose(col, col.round()), f"integer dim {d} non-integer-valued"


# Widen the safety net: the **non-bo_loop** arm of the unified dispatcher.
# Parametrised over the baselines whose upstream library is typically installed
# in production environments (HEBO, SMAC, Optuna/TPE, TuRBO). Each cell:
#   - skips cleanly when the upstream lib isn't available locally
#     (this venv has none of them; the cluster `mvbo` conda env has all);
#   - runs a tiny (3-init + 3-iter) cell via ``get_method`` so the unified
#     dispatcher's ``baseline -> METHOD_REGISTRY -> Method.run()`` path is
#     exercised end-to-end;
#   - asserts shape + invariants that hold for every Method
#     (``BOResult.X_all`` shape, ``best_y`` finite + equals ``y_all.min()``,
#     ``best_values`` monotone, integer/categorical dim discreteness);
#   - pins ``best_y`` when ``expected_best_y`` is not None. All four were
#     captured on the cluster ``mvbo`` conda env (2026-05-11). To re-capture
#     (e.g. after an intentional behaviour change), on that env run per method
#       python -c "import torch,numpy as np; torch.manual_seed(0); np.random.seed(0); from mvbo.benchmarks import get_benchmark; from mvbo.baselines import get_baseline; bm=get_benchmark('branin_categorical'); print(repr(get_baseline('<name>',search_space=bm.search_space,objective_fn=bm,n_init=3,n_iterations=3,seed=0,wandb_run=None,optimal_value=None).run().best_y))"
#     and update the tuple below. If a method's number jitters across two runs
#     (GP-based methods aren't always bit-reproducible), loosen its tolerance
#     or reset it to ``None``. See
#     ``docs/migration_method_registry.md`` §"Migration safety net".
@pytest.mark.parametrize(
    "method_name,expected_best_y",
    [
        ("hebo",       4.294854),    # all four captured on cluster mvbo env 2026-05-11
        ("smac",       4.332415),
        ("optuna_tpe", 9.267931),
        ("turbo",      12.073751),
    ],
)
def test_baseline_method_dispatches_and_runs_end_to_end(
    method_name: str, expected_best_y: float | None,
) -> None:
    """Exercise the non-bo_loop arm of the unified ``get_method`` dispatcher.

    Skip cleanly when the upstream lib isn't installed; otherwise run a tiny
    cell, verify Method invariants, and (when pinned) assert ``best_y``
    matches the expected value.
    """
    pytest.importorskip(_BASELINE_UPSTREAM_DEP[method_name])

    torch.manual_seed(0)
    np.random.seed(0)
    from mvbo.benchmarks import get_benchmark

    benchmark = get_benchmark("branin_categorical")
    try:
        method = get_method(
            method_name,
            search_space=benchmark.search_space,
            objective_fn=benchmark,
            n_init=3,
            n_iterations=3,
            seed=0,
            wandb_run=None,
            optimal_value=None,
        )
        result = method.run()
    except ImportError as exc:
        # Some baselines defer the upstream import to .run() (or to a
        # nested submodule that the top-level importorskip can't reach).
        # Treat that as "lib unavailable in this env" rather than a failure.
        pytest.skip(f"{method_name}: upstream not importable at run() ({exc})")

    # --- Method-portable invariants (must hold for every Method) ---
    expected_n = 3 + 3  # n_init + n_iterations
    assert tuple(result.X_all.shape) == (expected_n, benchmark.search_space.dim)
    assert math.isfinite(result.best_y)
    assert result.best_y == float(result.y_all.min())
    assert all(
        result.best_values[i] >= result.best_values[i + 1]
        for i in range(len(result.best_values) - 1)
    ), "best_values must be monotone non-increasing"

    for d in benchmark.search_space.categorical_dims:
        n_cats = len(benchmark.search_space.variables[d].categories)
        col = result.X_all[:, d]
        assert (col >= 0).all() and (col <= n_cats - 1).all(), (
            f"{method_name}: cat dim {d} out of range"
        )
    for d in benchmark.search_space.integer_dims:
        col = result.X_all[:, d]
        assert torch.allclose(col, col.round()), (
            f"{method_name}: integer dim {d} non-integer-valued"
        )

    # --- Optional parity pin (populate once captured on a real env) ---
    if expected_best_y is not None:
        assert abs(result.best_y - expected_best_y) < 1e-4, (
            f"{method_name} parity broken: best_y={result.best_y!r}, "
            f"expected {expected_best_y!r}"
        )
