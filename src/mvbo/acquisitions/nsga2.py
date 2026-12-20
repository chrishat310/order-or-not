"""NSGA-II acquisition maximiser — the search HEBO actually runs.

Every arm in this repo maximises its acquisition by drawing a Sobol pool once
and taking the argmax (``AcquisitionOptimizer``, 2000 candidates) or a Pareto
pick (the ``tabpfn_*_mace`` arms, 512 candidates). That is a zeroth-order random
search: no iteration, no refinement. ``hebo_gp`` is the ONLY arm in the frozen
corpus with a real acquisition optimiser, and it gets one purely by delegating
to the external HEBO package, which runs
``EvolutionOpt(space, acq, pop=100, iters=100, es='nsga2')``
(``hebo/optimizers/hebo.py:165``) — 100 generations of a population of 100,
i.e. 10,000 acquisition evaluations per BO iteration against our 2,000, and
*iterated* rather than one-shot.

This module gives mvbo the same maximiser so the factor can be isolated. Paired
with ``gp_warp_mace`` (identical surrogate, identical MACE acquisition, Sobol
pool) it measures **the acquisition maximiser alone** — the contrast the paper
currently claims but does not have.

Why it is cheap here and expensive for an FM: NSGA-II needs 100 *sequential*
batched surrogate evaluations per BO iteration, where Sobol needs one. A GP
posterior is milliseconds, so the cost is negligible. A frozen TabPFN re-encodes
its whole conditioning context on every call, which is why the same swap on the
FM arms is ~100x more expensive.

Multi-objective by construction: MACE has three objectives, which is exactly why
HEBO uses NSGA-II rather than a scalar GA. We hand pymoo the same three and let
it evolve the front.
"""

from __future__ import annotations

import numpy as np
import torch

from mvbo.utils.search_space import MixedVariableSearchSpace

__all__ = ["nsga2_front"]


def _pymoo_vars(search_space: MixedVariableSearchSpace) -> dict:
    """Map the mvbo search space onto pymoo mixed variables, keyed x0..x{d-1}."""
    from pymoo.core.variable import Choice, Integer, Real

    out: dict = {}
    for i, var in enumerate(search_space.variables):
        if var.var_type == "continuous":
            out[f"x{i}"] = Real(bounds=(float(var.bounds[0]), float(var.bounds[1])))
        elif var.var_type == "integer":
            out[f"x{i}"] = Integer(bounds=(int(var.bounds[0]), int(var.bounds[1])))
        elif var.var_type == "categorical":
            out[f"x{i}"] = Choice(options=list(range(len(var.categories))))
        else:
            raise ValueError(f"Unsupported var_type: {var.var_type}")
    return out


def _dicts_to_tensor(rows, dim: int, dtype=torch.float64) -> torch.Tensor:
    """pymoo's array-of-dicts design representation -> (m, d) tensor."""
    if isinstance(rows, dict):
        rows = [rows]
    arr = np.empty((len(rows), dim), dtype=np.float64)
    for r, row in enumerate(rows):
        for i in range(dim):
            arr[r, i] = float(row[f"x{i}"])
    return torch.tensor(arr, dtype=dtype)


def nsga2_front(
    objectives_fn,
    search_space: MixedVariableSearchSpace,
    pop: int = 100,
    n_gen: int = 100,
    seed: int | None = None,
    x0: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Evolve the acquisition's Pareto front with NSGA-II; return the front.

    Args:
        objectives_fn: Callable (m, d) raw-space tensor -> (m, k) ndarray/tensor,
            **maximiser-aligned** (higher is better on every column). pymoo
            minimises, so the sign is flipped internally.
        search_space: mvbo search space; bounds and types are mapped to pymoo.
        pop: population size (HEBO: 100).
        n_gen: generations (HEBO: 100 — note its ``EvolutionOpt`` class default
            is 500, but the call site passes 100).
        seed: pymoo RNG seed.
        x0: optional (d,) incumbent seeded into the initial population, matching
            HEBO's ``initial_suggest=best_x``.

    Returns:
        (n_front, d) tensor of non-dominated designs, or None if pymoo returned
        no solution (caller should fall back).
    """
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.mixed import (
        MixedVariableDuplicateElimination,
        MixedVariableMating,
        MixedVariableSampling,
    )
    from pymoo.core.population import Population
    from pymoo.core.problem import Problem
    from pymoo.optimize import minimize

    dim = search_space.dim
    pvars = _pymoo_vars(search_space)

    # Probe the objective count once so the Problem is declared correctly.
    probe = search_space.sample_random(2)
    n_obj = int(np.asarray(objectives_fn(probe)).reshape(2, -1).shape[1])

    class _AcqProblem(Problem):
        def __init__(self) -> None:
            super().__init__(vars=pvars, n_obj=n_obj, n_constr=0)

        def _evaluate(self, para, out, *args, **kwargs):
            X = _dicts_to_tensor(para, dim)
            F = np.asarray(objectives_fn(X), dtype=np.float64).reshape(X.shape[0], -1)
            out["F"] = -F  # maximiser-aligned -> pymoo minimises

    problem = _AcqProblem()

    sampling = MixedVariableSampling()
    if x0 is not None:
        # Seed the incumbent into the initial population (HEBO's initial_suggest).
        init = sampling(problem, pop).get("X")
        row = {f"x{i}": float(x0.reshape(-1)[i]) for i in range(dim)}
        for i, var in enumerate(search_space.variables):
            if var.var_type in ("integer", "categorical"):
                row[f"x{i}"] = int(round(row[f"x{i}"]))
        init[0] = row
        sampling = Population.new("X", init)

    if n_obj == 1:
        # HEBO switches to a scalar GA when the acquisition has one objective
        # (`self.es = 'nsga2' if self.acq.num_obj > 1 else 'ga'`). Mirrored so
        # this maximiser is reusable for EI/UCB, not only MACE.
        from pymoo.core.mixed import MixedVariableGA

        algo = MixedVariableGA(pop_size=pop, sampling=sampling)
    else:
        algo = NSGA2(
            pop_size=pop,
            sampling=sampling,
            mating=MixedVariableMating(eliminate_duplicates=MixedVariableDuplicateElimination()),
            eliminate_duplicates=MixedVariableDuplicateElimination(),
        )
    res = minimize(problem, algo, ("n_gen", n_gen), seed=seed, verbose=False)
    if res.X is None:
        return None
    return search_space.clamp(_dicts_to_tensor(res.X, dim))
