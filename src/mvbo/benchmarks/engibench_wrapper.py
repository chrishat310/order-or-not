"""EngiBench wrapper — expose EngiBench problems as BO objectives (placeholder)."""

from __future__ import annotations

import torch

from mvbo.utils.search_space import MixedVariableSearchSpace, VariableDef


class EngiBenchObjective:
    """Wraps an EngiBench problem as a BO objective.

    Status: PLACEHOLDER — implement after core BO loop is validated on synthetics.

    EngiBench problems expose:
        - problem.design_space: defines variable types and bounds
        - problem.conditions: additional constraints
        - problem.objectives: list of (name, direction) tuples
        - problem.check_constraints(design, config): returns list of violations
        - problem.simulate(design, config): returns dict of objective values

    Usage pattern (once implemented):
        from engibench.problems import SomeProblem
        obj = EngiBenchObjective(SomeProblem, seed=0)
        result = obj.evaluate(x)
    """

    def __init__(self, problem_class, seed: int = 0, **kwargs) -> None:
        """
        Args:
            problem_class: An EngiBench problem class (not instance).
            seed: Random seed for stochastic problems.
            **kwargs: Additional arguments forwarded to the problem constructor.
        """
        raise NotImplementedError(
            "EngiBenchObjective is a placeholder. "
            "Implement after core BO loop is validated on synthetic benchmarks."
        )

    def _build_search_space(self) -> MixedVariableSearchSpace:
        """Convert EngiBench design_space + conditions to MixedVariableSearchSpace."""
        raise NotImplementedError

    def _tensor_to_design(self, x: torch.Tensor) -> dict:
        """Convert a flat tensor back to an EngiBench design dict."""
        raise NotImplementedError

    def _get_default_config(self) -> dict:
        """Return the default simulation configuration."""
        raise NotImplementedError

    def evaluate(self, x: torch.Tensor) -> float:
        """Evaluate objective at x.

        Args:
            x: (d,) design tensor.

        Returns:
            Scalar objective value (minimisation). Returns inf if constraints violated.
        """
        raise NotImplementedError
