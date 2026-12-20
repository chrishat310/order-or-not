"""Common interface for external baseline optimizers.

Each baseline wraps a third-party optimizer (SMAC, HEBO, Optuna,
MCBO, …) but exposes the same ``run() -> BOResult`` contract that
:class:`mvbo.bo_loop.BayesianOptimizationLoop` provides so
``scripts/run_experiment.py`` can dispatch to either code path with no
downstream changes.

Layer-1 of the method-registry refactor (see
``docs/migration_method_registry.md``) makes :class:`BaseBaseline` a
back-compat alias for :class:`mvbo.optimizers.base.Method` — every existing
baseline subclass therefore automatically participates in
``mvbo.optimizers.METHOD_REGISTRY`` with no per-class changes. New code
should subclass :class:`Method` directly.
"""

from __future__ import annotations

from mvbo.optimizers.base import Method


class BaseBaseline(Method):
    """Back-compat alias. Inherits the full :class:`Method` contract.

    New baselines may subclass :class:`Method` directly; subclassing
    :class:`BaseBaseline` continues to work indefinitely.
    """
    pass
