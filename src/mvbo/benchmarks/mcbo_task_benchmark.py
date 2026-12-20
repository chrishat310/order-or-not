"""Adapter exposing MCBO combinatorial tasks as mvbo benchmark cells.

Handles mixed Ackley-53 (with continuous MCBO params) and the MCBO
even-function categorical mapping.
Only ``ackley_53d`` is wired into the registry here (see
``_COMBINATORIAL_FACTORIES`` in benchmark_registry.py) — pest_control /
ackley_cat / rastrigin_cat / schwefel_cat are left
unported as out of scope.

MCBO (Dreczkowski, Grosnit & Bou-Ammar 2023, NeurIPS D&B; arXiv:2306.09803)
ships the standard *combinatorial* mixed-variable benchmarks the mvbo suite was
missing — pure high-cardinality / many-dimensional categorical problems that
genuinely exercise categorical-specialist methods (Casmopolitan, BODi),
unlike the low-K, mostly-separable categoricals in the synthetic suite.

``MCBOTaskBenchmark`` wraps any ``mcbo.task_factory`` task as a ``BaseBenchmark``:
it maps mvbo's index-encoded categorical tensor onto MCBO's value-encoded
``pandas`` input and calls the task's ``evaluate``. MCBO is imported lazily
(after the gpytorch>=1.10 compat shim the baselines also rely on), so importing
the benchmark registry never pulls MCBO in unless a combinatorial cell is built.

Cell provided here:
  * ``ackley_53d`` — Mixed Ackley-53 (Wan et al. 2021, Casmopolitan): 50 binary
    nominal + 3 continuous = 53 dims, the canonical mixed-categorical+continuous
    benchmark.

Minimisation; ``optimal_value`` is None unless the discrete-grid optimum is
reachable and known (see ``nominal_grid="onesided"`` below), so analyses
should rank on raw best-y / empirical-best gap where it is not.

EVEN-OBJECTIVE FIX (f07aaeb): MCBO discretises the symmetric domain [-D, D]
into num_categories grid points. For EVEN objectives (Ackley, Rastrigin)
f(-v) = f(v), so a symmetric grid makes the category choice a no-op —
categorical dims are inert and the optimum is unreachable (ackley_53d was
verified fully degenerate under the plain symmetric grid: flipping any/all 50
dims left the objective at 21.5068; global min 0 unreachable). Passing
``nominal_grid="onesided"`` remaps each nominal dim's categories onto a
one-sided [0, D] grid so distinct categories genuinely differ and category 0
is optimal — verified: all-cat0 reaches the true optimum 0.0 with all dims
active. ackley_53d is wired with this fix from the start on this branch.
"""

from __future__ import annotations

import numpy as np
import torch

from mvbo.benchmarks.benchmark_definitions import BaseBenchmark
from mvbo.utils.search_space import MixedVariableSearchSpace, VariableDef


class MCBOTaskBenchmark(BaseBenchmark):
    """Wrap an MCBO ``task_factory`` task as an mvbo categorical benchmark."""

    def __init__(
        self,
        task_name: str,
        optimal: float | None = None,
        nominal_grid: str | None = None,
        **task_kwargs,
    ) -> None:
        # MCBO needs the gpytorch lazify/delazify compat shim installed first
        # (same path the mvbo baselines use); a bare `import mcbo` fails otherwise.
        from mvbo.baselines.mcbo_baseline import _install_gpytorch_compat_shim

        _install_gpytorch_compat_shim()
        from mcbo import task_factory

        self._task = task_factory(task_name, **task_kwargs)
        mcbo_ss = self._task.get_search_space()
        params = list(mcbo_ss.params.values())

        self._colnames: list[str] = []
        self._kinds: list[str] = []          # "cat" or "cont", per dim
        self._catvals: list[list | None] = []  # category values for "cat" dims, else None
        variables: list[VariableDef] = []
        for p in params:
            self._colnames.append(p.name)
            cats = getattr(p, "categories", None) or getattr(p, "all_values", None)
            if cats is not None:  # NominalPara
                cats = list(cats)
                if nominal_grid == "onesided":
                    # Symmetric MCBO grid [-D, D] makes categories inert under
                    # EVEN objectives (Ackley): f(-v)=f(v). Remap to a one-sided
                    # [0, D] grid so distinct categories differ and category 0 is
                    # optimal (the discrete optimum becomes reachable).
                    _D = max(abs(float(c)) for c in cats)
                    cats = list(np.linspace(0.0, _D, len(cats)))
                self._kinds.append("cat")
                self._catvals.append(cats)
                variables.append(VariableDef(p.name, "categorical", categories=[str(c) for c in cats]))
            elif hasattr(p, "lb") and hasattr(p, "ub"):  # NumericPara (continuous)
                self._kinds.append("cont")
                self._catvals.append(None)
                variables.append(VariableDef(p.name, "continuous", bounds=(float(p.lb), float(p.ub))))
            else:
                raise ValueError(f"Unsupported MCBO param type {type(p).__name__} for {p.name!r}")

        self.search_space = MixedVariableSearchSpace(variables=variables)
        self._optimal = optimal
        self.n_evals = 0

    def __call__(self, x: torch.Tensor) -> float:
        """Evaluate one point. ``x`` holds category INDICES for categorical dims and
        raw continuous values for continuous dims (mvbo's encoding)."""
        import pandas as pd

        row: dict[str, list] = {}
        for i, (name, kind, cats) in enumerate(zip(self._colnames, self._kinds, self._catvals)):
            if kind == "cat":
                idx = max(0, min(int(round(float(x[i]))), len(cats) - 1))
                row[name] = [cats[idx]]
            else:
                row[name] = [float(x[i])]
        df = pd.DataFrame(row, columns=self._colnames)
        y = float(self._task.evaluate(df).ravel()[0])
        self.n_evals += 1
        return y

    def optimal_value(self) -> float | None:
        return self._optimal


def make_ackley_53d() -> MCBOTaskBenchmark:
    """Mixed Ackley-53 (Wan et al. 2021, Casmopolitan): 50 binary nominal + 3 continuous."""
    return MCBOTaskBenchmark(
        "ackley",
        num_dims=[50, 3],
        variable_type=["nominal", "num"],
        num_categories=[2] * 50,
        nominal_grid="onesided",
    )
