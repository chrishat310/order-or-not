"""Tests for the two factors that separate `gp_warp_mace` from `hebo_gp`.

The chain the acquisition-factorial run is trying to make single-factor is

    gp -> hebo_gp_ei -> gp_warp_mace -> +nsga2 -> +hebo_power -> hebo_gp
          (warp)        (MACE)          (maximiser) (output warp)  (GP impl)

`MACE` itself is covered in test_mace_acquisition.py. This file covers the two
new factors: HEBO's output power-transform, and the NSGA-II maximiser.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mvbo.acquisitions.nsga2 import nsga2_front
from mvbo.transforms.output_transforms import HEBOPowerTransform, get_output_transform
from mvbo.utils.search_space import MixedVariableSearchSpace, VariableDef


# ---------------------------------------------------------------------------
# HEBO output power transform
# ---------------------------------------------------------------------------
def test_registered_under_hebo_power():
    assert isinstance(get_output_transform("hebo_power"), HEBOPowerTransform)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_hebos_power_transform_pipeline(seed: int):
    """Equivalence with `hebo/optimizers/hebo.py:124-135` on the same y."""
    from sklearn.preprocessing import power_transform

    rng = np.random.default_rng(seed)
    y_np = rng.lognormal(1.0, 1.0, size=64)          # strictly positive -> box-cox branch
    y = torch.tensor(y_np, dtype=torch.float64)

    t = HEBOPowerTransform()
    t.fit(y)
    ours = t.transform(y).numpy()

    # HEBO scales by std FIRST, then power-transforms.
    ref = power_transform(
        (y_np / y_np.std()).reshape(-1, 1), method=t.method_
    ).reshape(-1)
    # Tolerance is set by sklearn's Brent search for lambda, which terminates
    # slightly differently between `fit().transform()` and `power_transform()`
    # (~1e-8 absolute). Not a formula difference.
    np.testing.assert_allclose(ours, ref, rtol=1e-6, atol=1e-7)


def test_selects_box_cox_for_positive_and_yeo_johnson_otherwise():
    pos = torch.tensor(np.random.default_rng(0).lognormal(1.0, 1.0, 64), dtype=torch.float64)
    mixed = torch.tensor(np.random.default_rng(0).normal(0.0, 3.0, 64), dtype=torch.float64)

    tp, tm = HEBOPowerTransform(), HEBOPowerTransform()
    tp.fit(pos)
    tm.fit(mixed)
    assert tp.method_ in ("box-cox", "yeo-johnson")   # box-cox first, may fall back
    assert tm.method_ == "yeo-johnson", "y.min() <= 0 must take the yeo-johnson branch"


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_round_trips(seed: int):
    y = torch.tensor(
        np.random.default_rng(seed).lognormal(0.5, 1.0, 64), dtype=torch.float64
    )
    t = HEBOPowerTransform()
    t.fit(y)
    np.testing.assert_allclose(t.untransform(t.transform(y)).numpy(), y.numpy(), rtol=1e-6)


def test_degenerate_y_falls_back_to_raw_like_hebo():
    """HEBO's bare `except` leaves y RAW, not standardized. Constant y is the
    cleanest trigger; the fallback must be passthrough."""
    y = torch.full((32,), 3.0, dtype=torch.float64)
    t = HEBOPowerTransform()
    t.fit(y)
    assert t.method_ == "raw"
    assert torch.equal(t.transform(y), y)
    assert torch.equal(t.untransform(y), y)


def test_transform_actually_changes_y():
    """Guard against a silent no-op arm: on skewed y it must differ from both
    the raw values and a plain standardization."""
    y = torch.tensor(np.random.default_rng(3).lognormal(0.0, 1.5, 96), dtype=torch.float64)
    t = HEBOPowerTransform()
    t.fit(y)
    out = t.transform(y)
    assert t.method_ != "raw"
    std = (y - y.mean()) / y.std()
    assert float((out - std).abs().max()) > 1e-3, "must differ from plain standardize"


# ---------------------------------------------------------------------------
# NSGA-II maximiser
# ---------------------------------------------------------------------------
def _mixed_space() -> MixedVariableSearchSpace:
    return MixedVariableSearchSpace([
        VariableDef("c0", "continuous", bounds=(-2.0, 2.0)),
        VariableDef("i0", "integer", bounds=(0, 9)),
        VariableDef("k0", "categorical", categories=["a", "b", "c"]),
    ])


def _two_objectives(X: torch.Tensor) -> np.ndarray:
    """Maximiser-aligned. Both objectives peak at c0=0; the second also rewards
    small i0, so the front is a genuine trade-off."""
    c0 = X[:, 0].numpy()
    i0 = X[:, 1].numpy()
    return np.stack([-(c0**2), -(c0**2) - 0.1 * i0], axis=1)


def test_returns_valid_in_bounds_designs():
    space = _mixed_space()
    front = nsga2_front(_two_objectives, space, pop=20, n_gen=5, seed=0)

    assert front is not None and front.shape[1] == 3
    assert (front[:, 0] >= -2.0).all() and (front[:, 0] <= 2.0).all()
    assert torch.equal(front[:, 1], front[:, 1].round()), "integer dim must be integral"
    assert (front[:, 1] >= 0).all() and (front[:, 1] <= 9).all()
    assert (front[:, 2] >= 0).all() and (front[:, 2] <= 2).all()


def test_front_is_non_dominated():
    from mvbo.acquisitions.mace import pareto_front_max

    space = _mixed_space()
    front = nsga2_front(_two_objectives, space, pop=20, n_gen=10, seed=0)
    F = _two_objectives(front)
    assert len(pareto_front_max(F)) == F.shape[0], "every returned point must be non-dominated"


def test_beats_sobol_at_matched_budget():
    """The whole point of the arm: NSGA-II must actually search better than the
    one-shot random draw it replaces. Budget-matched (pop*n_gen == n_sobol)."""
    space = _mixed_space()
    pop, n_gen = 20, 25                      # 500 evaluations
    front = nsga2_front(_two_objectives, space, pop=pop, n_gen=n_gen, seed=0)
    best_nsga = _two_objectives(front)[:, 0].max()

    torch.manual_seed(0)
    sobol = space.sample_random(pop * n_gen)
    best_sobol = _two_objectives(sobol)[:, 0].max()

    assert best_nsga > best_sobol, f"nsga2 {best_nsga:.5f} !> sobol {best_sobol:.5f}"


def test_seeds_the_incumbent_into_the_population():
    """HEBO passes initial_suggest=best_x; x0 must be honoured, not ignored."""
    space = _mixed_space()
    x0 = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)   # the global optimum
    front = nsga2_front(_two_objectives, space, pop=8, n_gen=1, seed=0, x0=x0)
    # With 1 generation from a population seeded with the exact optimum, the
    # front must contain a point at least as good as x0 on objective 0.
    assert _two_objectives(front)[:, 0].max() >= _two_objectives(x0.unsqueeze(0))[0, 0] - 1e-12
