"""Regression tests for acquisition optimizer behavior."""

import pytest
import torch

from mvbo.acquisitions.optimizer import AcquisitionOptimizer
from mvbo.utils.search_space import MixedVariableSearchSpace, VariableDef


def _mixed_space() -> MixedVariableSearchSpace:
    return MixedVariableSearchSpace(
        variables=[
            VariableDef("x", "continuous", bounds=(0.0, 1.0)),
            VariableDef("n", "integer", bounds=(0, 5)),
            VariableDef("c", "categorical", categories=["A", "B", "C", "D"]),
        ]
    )


def test_sobol_sampling_advances_between_calls_with_seed():
    """With a fixed seed, candidate sets should be reproducible but not identical per call."""
    opt = AcquisitionOptimizer(n_candidates=64, sampler="sobol", seed=7)
    space = _mixed_space()

    X_first = opt._sample_candidates(space)
    X_second = opt._sample_candidates(space)

    assert not torch.equal(X_first, X_second)


def test_sobol_sampling_respects_categorical_and_integer_constraints():
    opt = AcquisitionOptimizer(n_candidates=128, sampler="sobol", seed=0)
    space = _mixed_space()

    X = opt._sample_candidates(space)

    # Integer dim stays integral and in-bounds.
    assert (X[:, 1] == X[:, 1].round()).all()
    assert (X[:, 1] >= 0).all() and (X[:, 1] <= 5).all()

    # Categorical dim stays integral and in-bounds.
    assert (X[:, 2] == X[:, 2].round()).all()
    assert (X[:, 2] >= 0).all() and (X[:, 2] <= 3).all()


def test_botorch_acqf_uses_optimize_acqf_for_pure_continuous_spaces(monkeypatch):
    botorch_optimize = pytest.importorskip("botorch.optim.optimize")

    calls = {}

    def fake_optimize_acqf(**kwargs):
        calls.update(kwargs)
        return torch.tensor([[0.25]], dtype=torch.float64), None

    monkeypatch.setattr(botorch_optimize, "optimize_acqf", fake_optimize_acqf)

    space = MixedVariableSearchSpace(
        variables=[VariableDef("x", "continuous", bounds=(0.0, 1.0))]
    )
    opt = AcquisitionOptimizer(n_candidates=32, sampler="botorch_acqf", seed=0)

    result = opt.optimize(
        acquisition_fn=lambda X, surrogate: torch.zeros(X.shape[0], dtype=torch.float64),
        surrogate=object(),
        search_space=space,
        batch_size=1,
        botorch_acqf=object(),
        botorch_bounds=torch.tensor([[0.0], [1.0]], dtype=torch.float64),
        fixed_features_list=[],
    )

    assert calls["q"] == 1
    assert calls["raw_samples"] == 32
    assert torch.allclose(result, torch.tensor([[0.25]], dtype=torch.float64))
