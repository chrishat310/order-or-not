"""Equivalence tests for the MACE acquisition against HEBO's own implementation.

The point of the `gp_warp_mace` arm is to isolate MACE inside the confounded
`hebo_gp - hebo_gp_ei` contrast. That only works if our MACE *is* HEBO's MACE,
so the load-bearing test here compares Pareto fronts against the real
`hebo.acquisitions.acq.MACE` on identical (mu, sigma) inputs.

HEBO is an optional dependency; the equivalence tests skip when it is absent.
The self-consistency tests always run.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mvbo.acquisitions.mace import MACE, mace_kappa, pareto_front_max


class _StubSurrogate:
    """Returns fixed (mean, variance) regardless of X — lets the tests control
    the predictive exactly, which is what both implementations consume."""

    def __init__(self, mean: torch.Tensor, variance: torch.Tensor) -> None:
        self._mean = mean
        self._variance = variance

    def predict(self, X: torch.Tensor):
        return self._mean, self._variance


def _draw_predictive(n: int, seed: int, tail: bool = False):
    """(mu, var) for n candidates. `tail=True` pushes mu far above tau so EI/PI
    underflow — the regime HEBO's asymptotic branch exists for."""
    rng = np.random.default_rng(seed)
    mu = rng.normal(8.0 if tail else 0.0, 1.0, size=n)
    var = rng.uniform(0.01, 1.0, size=n)
    return (
        torch.tensor(mu, dtype=torch.float64),
        torch.tensor(var, dtype=torch.float64),
    )


# ---------------------------------------------------------------------------
# Self-consistency
# ---------------------------------------------------------------------------
def test_returns_one_hot_on_the_pareto_front():
    mu, var = _draw_predictive(200, seed=0)
    acq = MACE(tau=0.0, kappa=2.0, seed=7)
    out = acq(torch.zeros(200, 3), _StubSurrogate(mu, var))

    assert out.shape == (200,)
    assert out.sum() == pytest.approx(1.0)
    chosen = int(out.argmax())
    front = pareto_front_max(acq.objectives(torch.zeros(200, 3), _StubSurrogate(mu, var)))
    assert chosen in front, "selected candidate must be non-dominated"


def test_selection_is_deterministic_at_fixed_seed():
    mu, var = _draw_predictive(200, seed=1)
    surr = _StubSurrogate(mu, var)
    a = MACE(tau=0.0, kappa=2.0, seed=42)(torch.zeros(200, 3), surr)
    b = MACE(tau=0.0, kappa=2.0, seed=42)(torch.zeros(200, 3), surr)
    assert torch.equal(a, b)


def test_objectives_are_finite_in_the_underflow_tail():
    """Without HEBO's asymptotic branch these are -inf and the front collapses."""
    mu, var = _draw_predictive(300, seed=2, tail=True)
    F = MACE(tau=0.0, kappa=2.0).objectives(torch.zeros(300, 3), _StubSurrogate(mu, var))
    assert np.isfinite(F).all(), "log EI / log PI must stay finite in the far tail"


def test_kappa_matches_hebos_schedule():
    # hebo/optimizers/hebo.py:160 with upsi=0.5, delta=0.01.
    for n_obs, dim in [(1, 2), (20, 4), (220, 10)]:
        it = max(1, n_obs)
        expected = np.sqrt(
            0.5 * 2 * ((2.0 + dim / 2.0) * np.log(it) + np.log(3 * np.pi**2 / (3 * 0.01)))
        )
        assert mace_kappa(n_obs, dim) == pytest.approx(expected)


def test_pareto_front_max_on_a_known_case():
    # (0,0) is dominated by everything; the other three are mutually non-dominated.
    F = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    assert set(pareto_front_max(F).tolist()) == {1, 2, 3}


# ---------------------------------------------------------------------------
# Equivalence with HEBO
# ---------------------------------------------------------------------------
hebo_acq = pytest.importorskip("hebo.acquisitions.acq", reason="HEBO not installed")


class _StubHEBOModel:
    """Minimal duck-type for hebo's MACE: .predict(x, xe) -> (py, ps2), .noise.

    Returns **float64**. HEBO's real models return float32, and in the EI tail
    the exact formula ``ps * (Phi * normed + phi)`` subtracts two nearly-equal
    tiny numbers — at ``normed ~ -5`` that cancellation destroys the float32
    result (observed: log EI off by ~2 nats, i.e. a factor of 8 in EI). That is
    a precision property of HEBO's pipeline, not part of MACE's definition, so
    the equivalence test feeds float64 to compare the *formulae*. Our arm keeps
    float64 deliberately.
    """

    num_out = 1

    def __init__(self, mean: torch.Tensor, variance: torch.Tensor) -> None:
        self._py = mean.reshape(-1, 1).to(torch.float32)
        self._ps2 = variance.reshape(-1, 1).to(torch.float32)
        # Zero noise: HEBO perturbs py by noise*randn inside eval(). We omit that
        # term by design (see mace.py docstring), so zero it to make the two
        # implementations comparable.
        self.noise = torch.zeros(1)

    def predict(self, x, xe):
        return self._py, self._ps2


def _normed(mu, var, tau, eps=1e-4):
    return ((tau - eps - mu) / var.sqrt()).numpy().astype(np.float64)


# float32 is trustworthy outside the cancellation band: above it EI is O(1);
# below -6 both implementations switch to the closed-form asymptotic branch.
_SOUND = "normed > -3 or normed < -6.5"


def _hebo_objectives(mu, var, tau, kappa, n):
    """HEBO's MACE output, negated into our maximisation convention."""
    out = hebo_acq.MACE(_StubHEBOModel(mu, var), best_y=tau, kappa=kappa).eval(
        torch.zeros(n, 1), torch.zeros(n, 0, dtype=torch.long)
    )
    # HEBO minimises (lcb, -logEI, -logPI); negate to compare under maximisation.
    return -out.detach().numpy().astype(np.float64)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("tail", [False, True])
def test_objectives_match_hebo_where_float32_is_sound(seed: int, tail: bool):
    """Formula identity: same predictive -> same three objectives.

    Restricted to candidates outside the float32 cancellation band. HEBO's
    ``out`` buffer is hard-coded float32 (``acq.py:164``), so its arithmetic
    cannot be promoted; inside the band its EI is destroyed by cancellation.
    That band is pinned separately by
    :func:`test_hebo_float32_loses_the_ei_tail_but_we_do_not`.
    """
    n = 400
    mu, var = _draw_predictive(n, seed=seed, tail=tail)
    tau, kappa = 0.0, 2.5

    ours = MACE(tau=tau, kappa=kappa).objectives(torch.zeros(n, 3), _StubSurrogate(mu, var))
    theirs = _hebo_objectives(mu, var, tau, kappa, n)

    z = _normed(mu, var, tau)
    sound = (z > -3.0) | (z < -6.5)
    assert sound.sum() > 20, "test data must exercise the comparable regime"

    np.testing.assert_allclose(ours[sound], theirs[sound], rtol=1e-4, atol=1e-5)


def test_hebo_float32_loses_the_ei_tail_but_we_do_not():
    """Pin the one deliberate divergence from HEBO, so it can never go silent.

    In ``normed in (-6, -3)`` the exact EI formula ``ps*(Phi*normed + phi)``
    subtracts two nearly-equal tiny numbers. float32 has ~7 digits and the
    cancellation eats all of them; float64 has ~16 and keeps ~9. We are the
    accurate one — checked against an independent scipy float64 reference.
    """
    scipy_stats = pytest.importorskip("scipy.stats")

    z_target = np.array([-3.5, -4.0, -4.5, -5.0, -5.5])
    ps = np.full_like(z_target, 0.4)
    tau, eps, kappa = 0.0, 1e-4, 2.5
    mu = tau - eps - z_target * ps  # invert normed = (tau - eps - mu)/ps

    mu_t = torch.tensor(mu, dtype=torch.float64)
    var_t = torch.tensor(ps**2, dtype=torch.float64)
    n = len(z_target)

    ours = MACE(tau=tau, kappa=kappa).objectives(torch.zeros(n, 3), _StubSurrogate(mu_t, var_t))
    theirs = _hebo_objectives(mu_t, var_t, tau, kappa, n)

    # Independent float64 reference (scipy, not torch).
    ref_ei = ps * (scipy_stats.norm.cdf(z_target) * z_target + scipy_stats.norm.pdf(z_target))
    ref_log_ei = np.log(ref_ei)

    np.testing.assert_allclose(ours[:, 1], ref_log_ei, rtol=1e-8)
    assert np.abs(theirs[:, 1] - ref_log_ei).max() > 0.5, (
        "expected HEBO's float32 EI to diverge in the cancellation band; if this "
        "now passes, HEBO changed its dtype and mace.py's note should be revisited"
    )


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_pareto_front_matches_hebo_in_the_saturated_regime(seed: int):
    """Front agreement where every candidate has O(1) EI, so float32 is exact
    enough for dominance comparisons to be stable."""
    n = 250
    rng = np.random.default_rng(1000 + seed)
    mu = torch.tensor(rng.normal(-1.0, 0.5, size=n), dtype=torch.float64)
    var = torch.tensor(rng.uniform(0.5, 2.0, size=n), dtype=torch.float64)
    tau, kappa = 0.0, 2.5

    our_front = set(
        pareto_front_max(
            MACE(tau=tau, kappa=kappa).objectives(torch.zeros(n, 3), _StubSurrogate(mu, var))
        ).tolist()
    )
    their_front = set(pareto_front_max(_hebo_objectives(mu, var, tau, kappa, n)).tolist())

    assert our_front == their_front, (
        f"front mismatch (seed={seed}): "
        f"ours-only={sorted(our_front - their_front)}, "
        f"theirs-only={sorted(their_front - our_front)}"
    )
