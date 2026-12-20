"""Tests for ``mvbo.utils.calibration.pit_at_x`` + bo_loop PIT logging.

The PIT diagnostic must (a) return a scalar in [0, 1] for any well-behaved
surrogate, (b) be ~0.5 when the observation equals the predictive mean,
(c) approach 1 (or 0) for far-tail observations, (d) gracefully degrade to
``nan`` when prediction fails, and (e) actually land in
``log_iteration``'s extra-dict under ``diagnostics/pit_at_proposed`` when
the bo_loop is run.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from mvbo.bo_loop import BayesianOptimizationLoop, BOConfig
from mvbo.surrogates.gp_surrogate import GPSurrogate
from mvbo.utils.calibration import (
    _DIAGNOSTIC_KEYS,
    calibration_diagnostics_at_x,
    pit_at_x,
)


# ---------------------------------------------------------------------------
# Direct unit tests of pit_at_x with synthetic surrogate stand-ins
# ---------------------------------------------------------------------------


class _GaussianStub:
    """Fake surrogate that returns a fixed Gaussian regardless of input.

    Used to validate the Gaussian-CDF path of ``pit_at_x``. No bar
    distribution; predict() returns (mean, var).
    """

    def __init__(self, mu: float, sigma: float) -> None:
        self.mu = mu
        self.sigma = sigma

    def predict_distribution(self, X: torch.Tensor) -> None:
        return None

    def predict(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = X.shape[0]
        return (torch.full((n,), self.mu, dtype=torch.float64),
                torch.full((n,), self.sigma ** 2, dtype=torch.float64))


class _BarDistStub:
    """Fake surrogate exposing TabPFN-shaped bar distribution.

    Borders define n_bins uniform bins on ``[-3, 3]``; probabilities are
    Gaussian-approximated at the bin centres (so this is a discretised
    standard normal, useful as a known reference for PIT).
    """

    def __init__(self, n_bins: int = 50) -> None:
        self.n_bins = n_bins
        borders = torch.linspace(-3.0, 3.0, n_bins + 1, dtype=torch.float64)
        centres = (borders[:-1] + borders[1:]) / 2.0
        # Discretised standard normal (un-normalised) → log-probs (logits)
        logits = -(centres ** 2) / 2.0
        # Renormalise so the bar-dist code's softmax(logits) returns these.
        # softmax is invariant to additive constants, so logits-as-logits is fine.
        self._logits = logits.unsqueeze(0)  # (1, n_bins)
        self._borders = borders

        class _Crit:
            borders = self._borders
        self._criterion = _Crit()

    def predict_distribution(self, X: torch.Tensor) -> dict:
        n = X.shape[0]
        return {
            "criterion": self._criterion,
            "logits": self._logits.expand(n, -1),
        }

    def predict(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Not used when predict_distribution returns a usable dist.
        n = X.shape[0]
        return torch.zeros(n, dtype=torch.float64), torch.ones(n, dtype=torch.float64)


def test_pit_gaussian_at_mean_is_half() -> None:
    surrogate = _GaussianStub(mu=2.0, sigma=1.0)
    x = torch.zeros(3, dtype=torch.float64)
    assert pit_at_x(surrogate, x, y=2.0) == pytest.approx(0.5, abs=1e-9)


def test_pit_gaussian_far_tails() -> None:
    surrogate = _GaussianStub(mu=0.0, sigma=1.0)
    x = torch.zeros(3, dtype=torch.float64)
    assert pit_at_x(surrogate, x, y=5.0) > 0.999
    assert pit_at_x(surrogate, x, y=-5.0) < 0.001


def test_pit_gaussian_handles_zero_variance() -> None:
    """If predicted variance is 0, pit_at_x must still return a finite [0,1]
    value, not raise. (The helper floors variance at 1e-12.)"""
    surrogate = _GaussianStub(mu=1.0, sigma=0.0)
    x = torch.zeros(2, dtype=torch.float64)
    pit_at = pit_at_x(surrogate, x, y=1.1)
    assert 0.0 <= pit_at <= 1.0


def test_pit_bar_distribution_at_mean_is_half() -> None:
    """Bar-distribution-discretised standard normal: PIT(y=0) ≈ 0.5."""
    surrogate = _BarDistStub(n_bins=50)
    x = torch.zeros(3, dtype=torch.float64)
    # The discretised PIT can differ slightly from the continuous normal CDF
    # because uniform-within-bin integration smooths the step at y=0.
    assert pit_at_x(surrogate, x, y=0.0) == pytest.approx(0.5, abs=5e-3)


def test_pit_bar_distribution_far_tails() -> None:
    surrogate = _BarDistStub(n_bins=50)
    x = torch.zeros(3, dtype=torch.float64)
    # y far below all bins → cdf at 0 borders
    assert pit_at_x(surrogate, x, y=-5.0) == pytest.approx(0.0, abs=1e-9)
    # y far above all bins → cdf at 1
    assert pit_at_x(surrogate, x, y=5.0) == pytest.approx(1.0, abs=1e-9)


def test_pit_returns_nan_when_prediction_fails() -> None:
    class _Broken:
        def predict_distribution(self, X): raise RuntimeError("no dist")
        def predict(self, X): raise RuntimeError("no predict either")
    pit = pit_at_x(_Broken(), torch.zeros(3, dtype=torch.float64), y=0.0)
    assert math.isnan(pit)


# ---------------------------------------------------------------------------
# Integration: bo_loop must inject diagnostics/pit_at_proposed into extra
# ---------------------------------------------------------------------------


def test_bo_loop_logs_pit_per_iter() -> None:
    """Run a tiny GP BO and confirm log_iteration was called with
    ``extra["diagnostics/pit_at_proposed"]`` in [0, 1] on every iter.

    Uses a 1-D continuous Branin-stand-in and 3 init + 2 BO iters so the
    test is cheap (<5 s on CPU).
    """
    from mvbo.utils.search_space import MixedVariableSearchSpace, VariableDef

    space = MixedVariableSearchSpace([
        VariableDef("x1", "continuous", bounds=(-5.0, 10.0)),
        VariableDef("x2", "continuous", bounds=(0.0, 15.0)),
    ])

    def objective(x: torch.Tensor) -> float:
        x1, x2 = float(x[0]), float(x[1])
        return float((x2 - 5.1 / (4 * math.pi ** 2) * x1 ** 2 + 5 / math.pi * x1 - 6) ** 2
                     + 10 * (1 - 1 / (8 * math.pi)) * math.cos(x1) + 10)

    config = BOConfig(n_init=4, n_iterations=2, seed=0, n_candidates=32,
                      candidate_sampler="sobol", use_bar_ei=False)

    # bo_loop.run() does ``from mvbo.utils.logging import log_iteration`` at
    # call time, so the import resolves to whatever ``mvbo.utils.logging``
    # exposes at that moment. Monkey-patching the attribute on the source
    # module captures every call without needing unittest.mock.patch.
    import mvbo.utils.logging as logging_mod
    captured: list[dict] = []
    real_log_iteration = logging_mod.log_iteration

    def _capture(*args, **kwargs):
        if "extra" in kwargs and kwargs["extra"]:
            captured.append(dict(kwargs["extra"]))
        return real_log_iteration(*args, **kwargs)

    logging_mod.log_iteration = _capture
    try:
        loop = BayesianOptimizationLoop(
            surrogate=GPSurrogate(),
            search_space=space,
            objective_fn=objective,
            config=config,
            wandb_run=None,
        )
        loop.run()
    finally:
        logging_mod.log_iteration = real_log_iteration

    assert len(captured) == config.n_iterations, (
        f"expected {config.n_iterations} log_iteration calls with extra, "
        f"got {len(captured)}"
    )
    for i, extra in enumerate(captured):
        assert "diagnostics/pit_at_proposed" in extra, (
            f"iter {i}: PIT key missing from extra dict"
        )
        pit = extra["diagnostics/pit_at_proposed"]
        assert math.isnan(pit) or 0.0 <= pit <= 1.0, (
            f"iter {i}: PIT={pit!r} not in [0,1]"
        )
        # Augmented suite: every diagnostic key must land in extra.
        for key in _DIAGNOSTIC_KEYS:
            full_key = f"diagnostics/{key}_at_proposed"
            assert full_key in extra, (
                f"iter {i}: {full_key} missing from extra dict"
            )


# ---------------------------------------------------------------------------
# Augmented suite: NLL, CRPS, n_modes, entropy, quantiles
# ---------------------------------------------------------------------------


class _BimodalBarStub:
    """Two-peak bar distribution for testing multimodality detection."""

    def __init__(self, n_bins: int = 60) -> None:
        borders = torch.linspace(-3.0, 3.0, n_bins + 1, dtype=torch.float64)
        centres = (borders[:-1] + borders[1:]) / 2.0
        # Mixture of two narrow Gaussians at ±1.5
        comp1 = torch.exp(-((centres - 1.5) ** 2) / 0.2)
        comp2 = torch.exp(-((centres + 1.5) ** 2) / 0.2)
        density = comp1 + comp2
        logits = torch.log(density + 1e-12)
        self._logits = logits.unsqueeze(0)
        self._borders = borders

        class _Crit:
            pass
        crit = _Crit()
        crit.borders = borders
        self._criterion = crit

    def predict_distribution(self, X: torch.Tensor) -> dict:
        n = X.shape[0]
        return {
            "criterion": self._criterion,
            "logits": self._logits.expand(n, -1),
        }

    def predict(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = X.shape[0]
        return torch.zeros(n, dtype=torch.float64), torch.ones(n, dtype=torch.float64)


def test_diagnostics_returns_full_dict() -> None:
    surrogate = _GaussianStub(mu=0.0, sigma=1.0)
    x = torch.zeros(3, dtype=torch.float64)
    d = calibration_diagnostics_at_x(surrogate, x, y=0.0)
    assert set(d.keys()) == set(_DIAGNOSTIC_KEYS)
    for key, val in d.items():
        assert isinstance(val, float), f"{key}: expected float, got {type(val)}"


def test_diagnostics_gaussian_known_values() -> None:
    """Sanity-check Gaussian closed-form metrics against textbook values."""
    surrogate = _GaussianStub(mu=0.0, sigma=1.0)
    x = torch.zeros(3, dtype=torch.float64)
    d = calibration_diagnostics_at_x(surrogate, x, y=0.0)
    # PIT at the mean is 0.5
    assert d["pit"] == pytest.approx(0.5, abs=1e-9)
    # NLL of N(0,1) at 0 is 0.5 * log(2π) ≈ 0.9189
    assert d["nll"] == pytest.approx(0.5 * math.log(2 * math.pi), abs=1e-9)
    # CRPS of N(0,1) at 0: 2/√(2π) - 1/√π ≈ 0.79788 - 0.56419 = 0.23369
    expected_crps = 2.0 / math.sqrt(2 * math.pi) - 1.0 / math.sqrt(math.pi)
    assert d["crps"] == pytest.approx(expected_crps, abs=1e-9)
    # Differential entropy of N(0,1) is 0.5 * log(2πe)
    assert d["entropy"] == pytest.approx(0.5 * math.log(2 * math.pi * math.e), abs=1e-9)
    # Gaussian is unimodal
    assert d["n_modes"] == 1.0
    # Median of N(0,1) is 0
    assert d["q50"] == pytest.approx(0.0, abs=1e-9)
    # 5–95% width: 2 * 1.6449 ≈ 3.2897
    assert d["width_5_95"] == pytest.approx(2 * 1.6449, abs=1e-3)


def test_diagnostics_bar_unimodal_n_modes_is_one() -> None:
    surrogate = _BarDistStub(n_bins=50)
    x = torch.zeros(3, dtype=torch.float64)
    d = calibration_diagnostics_at_x(surrogate, x, y=0.0)
    assert d["n_modes"] == 1.0
    # Centre of a discretised standard normal: PIT ≈ 0.5
    assert d["pit"] == pytest.approx(0.5, abs=5e-3)
    # NLL should be small and positive (peak density)
    assert math.isfinite(d["nll"]) and d["nll"] > 0


def test_diagnostics_bar_bimodal_n_modes_is_two() -> None:
    surrogate = _BimodalBarStub(n_bins=60)
    x = torch.zeros(3, dtype=torch.float64)
    d = calibration_diagnostics_at_x(surrogate, x, y=0.0)
    # Two peaks at ±1.5
    assert d["n_modes"] == 2.0, f"expected 2 modes, got {d['n_modes']}"
    # Symmetric mixture: PIT at centre ≈ 0.5
    assert d["pit"] == pytest.approx(0.5, abs=5e-2)
    # Centre y=0 is in the valley between modes — density is low → NLL is high
    # relative to a unimodal peak. Just check finite and positive.
    assert math.isfinite(d["nll"]) and d["nll"] > 0


def test_diagnostics_bar_crps_uniform_known_value() -> None:
    """CRPS of U(0,1) at y=0.5 has closed form 1/12 ≈ 0.08333."""

    class _UniformBarStub:
        def __init__(self) -> None:
            borders = torch.tensor([0.0, 1.0], dtype=torch.float64)
            self._borders = borders
            self._logits = torch.tensor([[0.0]], dtype=torch.float64)

            class _Crit:
                pass
            crit = _Crit()
            crit.borders = borders
            self._criterion = crit

        def predict_distribution(self, X):
            return {"criterion": self._criterion, "logits": self._logits}

        def predict(self, X):
            n = X.shape[0]
            return torch.full((n,), 0.5, dtype=torch.float64), torch.full((n,), 1 / 12, dtype=torch.float64)

    d = calibration_diagnostics_at_x(_UniformBarStub(), torch.zeros(2, dtype=torch.float64), y=0.5)
    assert d["crps"] == pytest.approx(1.0 / 12.0, abs=1e-9)


def test_diagnostics_quantiles_monotone() -> None:
    surrogate = _BarDistStub(n_bins=50)
    x = torch.zeros(3, dtype=torch.float64)
    d = calibration_diagnostics_at_x(surrogate, x, y=0.0)
    qs = [d["q10"], d["q25"], d["q50"], d["q75"], d["q90"]]
    assert qs == sorted(qs), f"quantiles not monotone: {qs}"
    # 5-95 width is positive
    assert d["width_5_95"] > 0


def test_diagnostics_returns_all_nan_when_prediction_fails() -> None:
    class _Broken:
        def predict_distribution(self, X): raise RuntimeError("no dist")
        def predict(self, X): raise RuntimeError("no predict either")
    d = calibration_diagnostics_at_x(_Broken(), torch.zeros(3, dtype=torch.float64), y=0.0)
    for key in _DIAGNOSTIC_KEYS:
        assert math.isnan(d[key]), f"{key}: expected nan, got {d[key]}"


def test_pit_at_x_backward_compat_unchanged() -> None:
    """The legacy pit_at_x wrapper must still return the PIT scalar only."""
    surrogate = _GaussianStub(mu=2.0, sigma=1.0)
    x = torch.zeros(3, dtype=torch.float64)
    pit = pit_at_x(surrogate, x, y=2.0)
    assert isinstance(pit, float)
    assert pit == pytest.approx(0.5, abs=1e-9)
