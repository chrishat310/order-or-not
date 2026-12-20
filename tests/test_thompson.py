"""Tests for the Thompson sampling acquisition (marginal TS / p_best sampling)."""

import torch

from mvbo.acquisitions.thompson import ThompsonSampling, thompson_sample_bar


class _Criterion:
    def __init__(self, borders):
        self.borders = borders


class _BarSurrogate:
    """Stub surrogate exposing a bar distribution with fixed logits."""

    def __init__(self, borders, logits):
        self._dist = {"criterion": _Criterion(borders), "logits": logits}

    def predict_distribution(self, X):
        return self._dist

    def predict(self, X):
        raise AssertionError("bar path should not fall back to predict()")


class _GaussianSurrogate:
    """Stub surrogate with no bar distribution (GP fallback path)."""

    def predict_distribution(self, X):
        return None

    def predict(self, X):
        mean = torch.tensor([1.0, 3.0, 2.0], dtype=torch.float64)
        var = torch.zeros(3, dtype=torch.float64)
        return mean, var


def test_thompson_sample_bar_returns_bin_centres():
    borders = torch.tensor([0.0, 1.0, 2.0, 3.0])
    # point 0: all mass in bin 0 (centre 0.5); point 1: all mass in bin 2 (centre 2.5)
    logits = torch.tensor([[100.0, 0.0, 0.0], [0.0, 0.0, 100.0]])
    samples = thompson_sample_bar({"criterion": _Criterion(borders), "logits": logits})
    assert torch.allclose(samples, torch.tensor([0.5, 2.5], dtype=torch.float64))


def test_thompson_argmax_selects_lowest_sampled_objective():
    """Negation convention: AcquisitionOptimizer maximises, so the candidate whose
    sampled objective is LOWEST must carry the HIGHEST acquisition value."""
    borders = torch.tensor([0.0, 1.0, 2.0, 3.0])
    logits = torch.tensor(
        [[0.0, 0.0, 100.0], [100.0, 0.0, 0.0], [0.0, 100.0, 0.0]]
    )
    acq = ThompsonSampling()
    values = acq(torch.zeros(3, 2), _BarSurrogate(borders, logits))
    assert values.argmax().item() == 1  # all mass in the lowest bin -> best candidate


def test_thompson_gp_fallback_is_negated_mean_at_zero_variance():
    acq = ThompsonSampling()
    values = acq(torch.zeros(3, 2), _GaussianSurrogate())
    assert torch.allclose(values, torch.tensor([-1.0, -3.0, -2.0], dtype=torch.float64))
    assert values.argmax().item() == 0
