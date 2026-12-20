"""Reproduce Janet Qian's benchmark suite for direct comparison (placeholder)."""

from __future__ import annotations

import torch

from mvbo.utils.search_space import MixedVariableSearchSpace


class JanetBenchmarkSuite:
    """Benchmark suite matching Janet Qian's MIT MEng thesis experiments.

    Status: PLACEHOLDER — implement once Janet's thesis results are available
    for direct comparison (Table 3.1 in the thesis).

    Janet's benchmark set covers:
        - Mixed-variable synthetic functions (Branin variants, etc.)
        - Engineering design problems with discrete categorical choices
        - Evaluation metric: log simple regret vs. number of evaluations

    This class should:
        1. Replicate the exact search spaces from Janet's experiments.
        2. Use the same random seeds for initial evaluations.
        3. Produce results directly comparable to Janet's Table 3.1.
    """

    BENCHMARK_NAMES: list[str] = [
        "branin_with_categoricals",
        # Add more as Janet's thesis is reviewed
    ]

    def __init__(self, benchmark_name: str, seed: int = 0) -> None:
        """
        Args:
            benchmark_name: One of BENCHMARK_NAMES.
            seed: Random seed for reproducibility.
        """
        raise NotImplementedError(
            "JanetBenchmarkSuite is a placeholder. "
            "Implement after reviewing Janet Qian's thesis benchmark specifications."
        )

    def get_search_space(self) -> MixedVariableSearchSpace:
        """Return the search space matching Janet's experiment."""
        raise NotImplementedError

    def evaluate(self, x: torch.Tensor) -> float:
        """Evaluate objective matching Janet's benchmark."""
        raise NotImplementedError

    def optimal_value(self) -> float:
        """Known optimal value for computing simple regret."""
        raise NotImplementedError
