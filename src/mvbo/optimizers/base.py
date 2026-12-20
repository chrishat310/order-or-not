"""Method — uniform contract for every BO method in the repo.

Every method (your `bo_loop` with a particular surrogate/acquisition/sampler,
plus every third-party-wrapped baseline — HEBO, SMAC, MCBO, etc.) implements
the same interface: construct with the problem instance, call ``.run() ->
BOResult``, emit wandb metrics via ``mvbo.utils.logging``. That uniformity is
what lets a single dispatcher in ``scripts/run_experiment.py`` route every
method through the same registry, and what makes adding a new framework
(GIT-BO, …) a one-file change.

This file ships the abstract base. ``BoLoopMethod`` (in
``mvbo/optimizers/bo_loop_method.py``) implements it for the in-repo BO loop;
``BaseBaseline`` (in ``mvbo/baselines/base.py``) is a back-compat alias so
every existing baseline class automatically participates.

See ``docs/migration_method_registry.md`` for the migration context.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, ClassVar

import torch

from mvbo.bo_loop import BOResult
from mvbo.utils.search_space import MixedVariableSearchSpace


class Method(ABC):
    """One BO method end-to-end.

    Subclasses configure the method (surrogate / acquisition / sampler /
    upstream-library hyperparams) and consume the problem instance via the
    base ``__init__``. ``run()`` executes init + iterations and returns a
    :class:`BOResult` whose contents (X_all, y_all, best_values, best_x) are
    method-agnostic so analysis code can ingest every method identically.
    """

    # What appears in wandb's ``surrogate.name`` config field for runs of this
    # method (e.g. ``"rf"`` for SMAC, ``"casmo_gp"`` for Casmopolitan). Empty
    # string means the runner falls back to ``cfg.surrogate.name`` (the legacy
    # behaviour for ``bo_loop`` runs — see ``scripts/run_experiment.py``).
    surrogate_label: ClassVar[str] = ""

    # Which arena(s) this method is valid in. The dispatcher does NOT enforce
    # this gate in Layer 1 (it's metadata only); a Layer-2 follow-up will
    # fail-fast on invalid combinations.
    problem_classes: ClassVar[frozenset[str]] = frozenset({"mixed_cat", "mixed_int"})

    # Plot-grouping tag for the analysis scripts ("pfn" | "gp" | "tree" |
    # "tpe" | "trust_region" | "other"). Lets the CD diagrams colour
    # TabPFN/PFNs4BO/GIT-BO together as the PFN family vs. the GP/tree/TPE
    # baselines without each analysis script hard-coding a method list.
    family: ClassVar[str] = "other"

    def __init__(
        self,
        search_space: MixedVariableSearchSpace,
        objective_fn: Callable[[torch.Tensor], float],
        n_init: int,
        n_iterations: int,
        seed: int = 0,
        wandb_run: object | None = None,
        optimal_value: float | None = None,
    ) -> None:
        self.search_space = search_space
        self.objective_fn = objective_fn
        self.n_init = n_init
        self.n_iterations = n_iterations
        self.seed = seed
        self.wandb_run = wandb_run
        self.optimal_value = optimal_value

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier used in wandb run configs and logging."""

    @abstractmethod
    def run(self) -> BOResult:
        """Execute init + BO iterations. Must log via ``mvbo.utils.logging``."""

    def _make_result(self, X_all: torch.Tensor, y_all: torch.Tensor) -> BOResult:
        """Build a :class:`BOResult` from the accumulated evaluations.

        Subclasses that maintain their own ``(X_all, y_all)`` tensors call
        this at the end of ``run()`` rather than constructing ``BOResult``
        directly, so the best-value trajectory and ``best_x`` are computed
        identically across methods.
        """
        if y_all.ndim != 1:
            y_all = y_all.reshape(-1)
        best_idx = int(y_all.argmin())
        best_values = [float(y_all[: i + 1].min()) for i in range(y_all.shape[0])]
        return BOResult(
            X_all=X_all,
            y_all=y_all,
            best_values=best_values,
            best_x=X_all[best_idx],
        )


__all__ = ["Method"]
