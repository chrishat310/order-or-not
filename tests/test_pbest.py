"""Tests for the probability-of-best acquisition (exact p_best quadrature)."""

import numpy as np
import torch

from mvbo.acquisitions.pbest import ProbabilityOfBest, pbest_from_bar


class _Criterion:
    def __init__(self, borders):
        self.borders = borders


def _dist(logits, n_bins=None):
    k = logits.shape[-1] if n_bins is None else n_bins
    borders = torch.linspace(0.0, float(k), k + 1)
    return {"criterion": _Criterion(borders), "logits": logits}


class _BarSurrogate:
    def __init__(self, logits):
        self._d = _dist(logits)

    def predict_distribution(self, X):
        return self._d


class _GaussianSurrogate:
    def predict_distribution(self, X):
        return None

    def predict(self, X):
        mean = torch.tensor([1.0, 3.0, 2.0], dtype=torch.float64)
        var = torch.zeros(3, dtype=torch.float64)
        return mean, var


def test_dominated_candidate_gets_probability_one():
    # candidate 0: all mass in the lowest bin; others: all mass in the highest
    logits = torch.tensor(
        [[100.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 100.0], [0.0, 0.0, 0.0, 100.0]]
    )
    p = pbest_from_bar(_dist(logits))
    assert p[0] > 0.999
    assert p[1] < 1e-3 and p[2] < 1e-3


def test_identical_candidates_split_uniformly():
    logits = torch.zeros(4, 6)  # four identical uniform bar distributions
    p = pbest_from_bar(_dist(logits))
    assert torch.allclose(p, torch.full((4,), 0.25, dtype=p.dtype), atol=0.02)


def test_probabilities_sum_to_one():
    rng = np.random.default_rng(3)
    logits = torch.tensor(rng.normal(size=(8, 12)) * 2.0)
    p = pbest_from_bar(_dist(logits))
    assert abs(float(p.sum()) - 1.0) < 0.02  # half-tie credit keeps it ~exact


def test_quadrature_matches_monte_carlo():
    rng = np.random.default_rng(7)
    logits = torch.tensor(rng.normal(size=(5, 10)) * 1.5)
    p = pbest_from_bar(_dist(logits))
    # MC reference: sample bins independently, argmin of bin index with random
    # within-bin tie-break (bins are the value grid, so lower bin = lower value)
    probs = torch.softmax(logits.double(), dim=-1).numpy()
    n = 200_000
    draws = np.stack([
        rng.choice(10, size=n, p=probs[i]) + rng.uniform(0, 1, size=n)
        for i in range(5)
    ])
    wins = np.bincount(draws.argmin(axis=0), minlength=5) / n
    assert np.abs(p.numpy() - wins).max() < 0.01


def test_gp_fallback_zero_variance_picks_lowest_mean():
    acq = ProbabilityOfBest(n_mc=256, seed=0)
    p = acq(torch.zeros(3, 2), _GaussianSurrogate())
    assert p.argmax().item() == 0
    assert abs(float(p.sum()) - 1.0) < 1e-9
