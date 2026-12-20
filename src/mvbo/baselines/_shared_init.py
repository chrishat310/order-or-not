"""Shared initial-design helpers.

Every baseline must warm-start from the SAME initial design as the in-repo
``bo_loop`` (``MixedVariableSearchSpace.sample_sobol``) instead of letting each
upstream library (MCBO, HEBO, Optuna, SMAC) generate its own init. Each library
samples init differently — and the per-seed audit showed the MCBO methods in
particular started from systematically worse incumbents (up to ~7x worse on
constrained cells) — so cross-method CD rankings were confounded by the
initialization, not the optimizer. Routing every method through one Sobol design
(identical evaluated points per (benchmark, seed)) removes that confound.

Optimization is MINIMIZATION everywhere (``objective_fn`` returns the cost to
minimize), so warm-started values are compared with ``min``.
"""

from __future__ import annotations

import torch

from mvbo.utils.search_space import MixedVariableSearchSpace


def shared_init_X(
    search_space: MixedVariableSearchSpace, n_init: int, seed: int
) -> torch.Tensor:
    """The canonical shared initial design — the same points ``bo_loop`` uses."""
    return search_space.sample_sobol(int(n_init), seed=int(seed))


def row_to_params(
    search_space: MixedVariableSearchSpace, x: torch.Tensor, *, categorical: str = "int"
) -> dict:
    """Flat design-tensor row -> ``{var_name: python value}``.

    ``categorical='int'`` returns the category index as ``int`` (MCBO/HEBO,
    whose category labels are integers); ``categorical='str'`` returns
    ``str(index)`` (Optuna/SMAC, whose choices are stringified indices).
    Continuous -> ``float``; integer -> ``int`` (rounded).
    """
    params: dict = {}
    for i, var in enumerate(search_space.variables):
        v = float(x[i])
        if var.var_type == "continuous":
            params[var.name] = float(v)
        elif var.var_type == "integer":
            params[var.name] = int(round(v))
        elif var.var_type == "categorical":
            idx = int(round(v))
            params[var.name] = str(idx) if categorical == "str" else int(idx)
    return params
