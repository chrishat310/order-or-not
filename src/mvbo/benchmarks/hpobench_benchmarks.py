"""HPOBench tabular surrogate benchmarks.

These benchmarks wrap the ``hpobench`` library's precomputed tabular lookup
tables — no real model training happens at query time. Evaluations are fast,
deterministic, and memoised on the benchmark instance.

Install: ``pip install --ignore-requires-python --no-deps git+https://github.com/automl/HPOBench.git``
         ``pip install openml``

Data is downloaded to ``~/.cache/hpobench/`` on first instantiation (~100 MB
per model / task combination).

``function_value`` returned by HPOBench is ``1 - accuracy``, already in
minimisation convention — no negation needed.

The search space is built dynamically from the benchmark's own ConfigSpace so
it is always consistent with whatever version of HPOBench is installed.
"""

from __future__ import annotations

from abc import abstractmethod

import torch

from mvbo.benchmarks.benchmark_definitions import BaseBenchmark
from mvbo.utils.search_space import MixedVariableSearchSpace, VariableDef


class _HPOBenchTabularBase(BaseBenchmark):
    """Base for HPOBench tabular surrogate benchmarks.

    Loads the benchmark eagerly so the search space can be derived directly
    from HPOBench's own ConfigSpace — no hardcoded hyperparameter lists.
    """

    def __init__(self, task_id: int, rng: int = 1) -> None:
        self._task_id = task_id
        self._rng = rng
        self._cache: dict[tuple, float] = {}
        self._bench = self._load_bench()
        self._hp_names: list[str] = []
        self._hp_values: list[list | None] = []  # None → continuous dim
        self.search_space = self._build_search_space()

    @abstractmethod
    def _load_bench(self): ...

    def _build_search_space(self) -> MixedVariableSearchSpace:
        cs = self._bench.configuration_space
        variables = []
        for name in cs.get_hyperparameter_names():
            hp = cs.get_hyperparameter(name)
            self._hp_names.append(name)
            if hasattr(hp, "sequence"):
                # OrdinalHyperparameter — discrete ordered sequence
                vals = list(hp.sequence)
                self._hp_values.append(vals)
                variables.append(
                    VariableDef(name, "categorical", categories=[str(v) for v in vals])
                )
            elif hasattr(hp, "choices"):
                # CategoricalHyperparameter
                vals = list(hp.choices)
                self._hp_values.append(vals)
                variables.append(
                    VariableDef(name, "categorical", categories=[str(v) for v in vals])
                )
            else:
                # UniformFloat / UniformInt — treat as continuous
                self._hp_values.append(None)
                variables.append(
                    VariableDef(name, "continuous", bounds=(float(hp.lower), float(hp.upper)))
                )
        return MixedVariableSearchSpace(variables=variables)

    def _x_to_config(self, x: torch.Tensor) -> dict:
        config = {}
        for i, (name, vals) in enumerate(zip(self._hp_names, self._hp_values)):
            if vals is not None:
                idx = max(0, min(int(round(float(x[i]))), len(vals) - 1))
                config[name] = vals[idx]
            else:
                config[name] = float(x[i])
        return config

    def __call__(self, x: torch.Tensor) -> float:
        key = tuple(round(float(v), 8) for v in x)
        if key in self._cache:
            return self._cache[key]
        config = self._x_to_config(x)
        result = self._bench.objective_function(configuration=config, rng=self._rng)
        val = float(result["function_value"])  # 1 - accuracy, already minimisation
        self._cache[key] = val
        return val

    def optimal_value(self) -> float | None:
        return None


class HPOBenchRF(_HPOBenchTabularBase):
    """HPOBench Random Forest tabular surrogate (OpenML task 31 by default)."""

    def __init__(self, task_id: int = 31, rng: int = 1) -> None:
        super().__init__(task_id=task_id, rng=rng)

    def _load_bench(self):
        from hpobench.benchmarks.ml.tabular_benchmark import TabularBenchmark  # type: ignore[import]
        return TabularBenchmark(model="rf", task_id=self._task_id, rng=self._rng)


class HPOBenchSVM(_HPOBenchTabularBase):
    """HPOBench SVM tabular surrogate (OpenML task 31 by default)."""

    def __init__(self, task_id: int = 31, rng: int = 1) -> None:
        super().__init__(task_id=task_id, rng=rng)

    def _load_bench(self):
        from hpobench.benchmarks.ml.tabular_benchmark import TabularBenchmark  # type: ignore[import]
        return TabularBenchmark(model="svm", task_id=self._task_id, rng=self._rng)


class HPOBenchXGB(_HPOBenchTabularBase):
    """HPOBench XGBoost tabular surrogate (OpenML task 31 by default)."""

    def __init__(self, task_id: int = 31, rng: int = 1) -> None:
        super().__init__(task_id=task_id, rng=rng)

    def _load_bench(self):
        from hpobench.benchmarks.ml.tabular_benchmark import TabularBenchmark  # type: ignore[import]
        return TabularBenchmark(model="xgb", task_id=self._task_id, rng=self._rng)


__all__ = ["HPOBenchRF", "HPOBenchSVM", "HPOBenchXGB"]
