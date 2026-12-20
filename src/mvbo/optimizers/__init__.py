"""Method registry — the unified dispatch surface for every BO method.

``METHOD_REGISTRY`` is the union of:

- ``BoLoopMethod`` under the key ``"bo_loop"`` (your in-repo BO loop with a
  configurable surrogate stack), and
- every entry of ``mvbo.baselines.BASELINE_REGISTRY`` (HEBO, SMAC, Optuna
  TPE, TuRBO, PR / HEBO-warped PR, MCBO wrappers, TabPFN-in-MCBO).

All baselines auto-register because :class:`mvbo.baselines.base.BaseBaseline`
inherits from :class:`mvbo.optimizers.base.Method` — they're already valid
``Method`` subclasses.

Layer-1 implementation detail: ``BASELINE_REGISTRY`` is imported **lazily**
via :func:`_build_method_registry` and module-level :func:`__getattr__` to
avoid the circular import that would otherwise arise from
``mvbo.baselines.base`` importing ``Method`` from this package (loading this
package triggers ``__init__.py``; eagerly importing ``BASELINE_REGISTRY``
here would re-enter ``mvbo.baselines`` mid-load and fail). The lazy approach
is invisible to callers — ``from mvbo.optimizers import METHOD_REGISTRY``
and ``get_method(...)`` behave exactly as if the registry were eager.

See ``docs/migration_method_registry.md`` for the migration context.
"""

from __future__ import annotations

from mvbo.optimizers.base import Method
from mvbo.optimizers.bo_loop_method import BoLoopMethod

_METHOD_REGISTRY_CACHE: dict[str, type[Method]] | None = None


def _build_method_registry() -> dict[str, type[Method]]:
    """Construct ``METHOD_REGISTRY`` on first access (lazy import breaks the cycle)."""
    global _METHOD_REGISTRY_CACHE
    if _METHOD_REGISTRY_CACHE is None:
        from mvbo.baselines import BASELINE_REGISTRY  # noqa: PLC0415 — see module docstring

        _METHOD_REGISTRY_CACHE = {
            "bo_loop": BoLoopMethod,
            **BASELINE_REGISTRY,
        }
    return _METHOD_REGISTRY_CACHE


def __getattr__(name: str):
    """PEP 562 module-level attribute access for ``METHOD_REGISTRY``."""
    if name == "METHOD_REGISTRY":
        return _build_method_registry()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def get_method(name: str, **kwargs) -> Method:
    """Instantiate a registered method by name.

    ``kwargs`` are forwarded to the method's ``__init__``. For baselines
    these are the standard :class:`Method` base args (``search_space``,
    ``objective_fn``, ``n_init``, ``n_iterations``, ``seed``, ``wandb_run``,
    ``optimal_value``). For :class:`BoLoopMethod` the caller additionally
    passes ``surrogate_name``, ``surrogate_kwargs``, and the acquisition /
    sampler / transform fields.
    """
    registry = _build_method_registry()
    if name not in registry:
        raise ValueError(
            f"Unknown method {name!r}. Choose from: {sorted(registry)}"
        )
    return registry[name](**kwargs)


def get_surrogate_label(name: str) -> str:
    """Return the wandb ``surrogate.name`` label for a registered method.

    Empty string means the caller should fall back to ``cfg.surrogate.name``
    (used by :class:`BoLoopMethod` — its label depends on which surrogate
    was selected at runtime, not on the method class itself).
    """
    registry = _build_method_registry()
    if name not in registry:
        raise ValueError(
            f"Unknown method {name!r}. Choose from: {sorted(registry)}"
        )
    return registry[name].surrogate_label or name


__all__ = [
    "METHOD_REGISTRY",
    "Method",
    "BoLoopMethod",
    "get_method",
    "get_surrogate_label",
]
