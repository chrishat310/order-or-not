"""MACE — Multi-objective ACquisition function Ensemble (HEBO's acquisition).

Cowen-Rivers, Lyu, Tutunov, Wang, Grosnit, Griffiths, Maraval, Jianye, Wang,
Peters & Bou-Ammar (2022). *HEBO: Pushing the Limits of Sample-Efficient
Hyper-parameter Optimisation.* JAIR 74, 1269-1349. arXiv:2012.03826.

Set-relative acquisition, same family as :class:`ThompsonSampling` and
:class:`ProbabilityOfBest`: the returned score depends on the whole candidate
batch, not on each candidate independently. MACE scores every candidate on
THREE objectives at once — LCB, log EI, log PI — takes the Pareto-non-dominated
set, and returns a seeded uniform pick off that front (HEBO's own prescription).

Why this arm exists
-------------------
On the frozen v3 corpus the contrast ``hebo_gp - hebo_gp_ei = +0.354`` bundles
MACE **and** NSGA-II **and** HEBO's own loop — 3.5x the largest surrogate effect
in the paper, attributable to none of the three. This acquisition isolates MACE:
dropped into mvbo's ``bo_loop`` with ``GPSurrogate(input_warp=True)`` and the
same Sobol-2000 candidate pool, the ONLY difference from ``hebo_gp_ei`` is the
selection rule.

Fidelity to HEBO (``hebo/acquisitions/acq.py:131-170``, ``hebo/optimizers/hebo.py:150-165``)
--------------------------------------------------------------------------------------------
* HEBO **minimises** ``(lcb, -log EI, -log PI)``; we **maximise**
  ``(-lcb, log EI, log PI)`` — the same Pareto front, sign-flipped for mvbo's
  maximiser-aligned acquisition contract.
* The log forms are load-bearing, not cosmetic. In the far tail EI and PI
  underflow to exactly 0, which would collapse hundreds of candidates into a
  tie and pollute the front; HEBO's asymptotic branch preserves the ordering
  there, so it is reproduced verbatim (``use_app`` below).
* ``kappa`` is HEBO's **adaptive GP-UCB schedule**, not a fixed 2.0 — the
  ``MACE(kappa=2.0)`` class default is overridden at HEBO's call site.
* ``tau`` is the model's **predicted mean at the incumbent** (HEBO's
  ``py_best``), not the observed minimum. HEBO computes ``y.min()`` and then
  deliberately discards it in favour of ``py_best``.

Deliberately NOT reproduced: HEBO perturbs ``py`` with a draw of observation
noise inside ``eval``. That belongs to HEBO's noise model rather than to MACE's
definition, and it would make the arm non-deterministic at fixed seed. Omitted,
and flagged here so the omission is visible rather than silent.

Convention: mvbo's ``bo_loop`` works in a transformed **minimisation** output
space (lower is better), matching HEBO's own convention, so the formulae carry
over without a sign flip on ``mu``/``tau``.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from mvbo.surrogates.base import BaseSurrogate

__all__ = ["MACE", "mace_kappa", "pareto_front_max"]

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


def mace_kappa(n_obs: int, dim: int, upsi: float = 0.5, delta: float = 0.01) -> float:
    """HEBO's adaptive GP-UCB kappa schedule (``hebo/optimizers/hebo.py:157-160``).

    ``kappa = sqrt(upsi * 2 * ((2 + d/2) * log(it) + log(3 * pi^2 / (3 * delta))))``
    with ``it`` = number of observations so far. Guarded at ``it >= 1``.

    Duplicated from ``baselines.tabpfn_mace_baseline._mace_kappa`` rather than
    imported: those three arms are in the frozen, cited corpus and their module
    must not be touched. Any change here must be mirrored there by hand.
    """
    it = max(1, int(n_obs))
    return float(
        np.sqrt(
            upsi * 2.0 * ((2.0 + dim / 2.0) * np.log(it) + np.log(3.0 * np.pi**2 / (3.0 * delta)))
        )
    )


def pareto_front_max(F: np.ndarray) -> np.ndarray:
    """Indices of the non-dominated rows of ``F`` (n, k) under MAXIMISATION of
    every column. O(n^2), vectorised over columns — ~40 ms at n=2000, k=3.

    Duplicated from ``baselines.tabpfn_mace_baseline._pareto_front_max`` for the
    same frozen-corpus reason as :func:`mace_kappa`.
    """
    F = np.asarray(F, dtype=np.float64)
    n = F.shape[0]
    nd = np.ones(n, dtype=bool)
    for i in range(n):
        ge = np.all(F >= F[i], axis=1)
        gt = np.any(F > F[i], axis=1)
        if np.any(ge & gt):
            nd[i] = False
    return np.where(nd)[0]


class MACE:
    """MACE acquisition: Pareto pick over (LCB, log EI, log PI).

    Maximiser-aligned per mvbo's acquisition contract, but **set-relative**: the
    returned tensor is a one-hot indicator of the selected candidate, so that
    ``AcquisitionOptimizer``'s ``argmax`` returns exactly MACE's choice. A
    per-candidate scalar cannot represent "uniform pick off the Pareto front",
    which is why the one-hot encoding is used rather than a dense score.

    Consequence: this acquisition supports ``batch_size == 1`` only. ``bo_loop``
    asserts that before constructing it.

    Args:
        tau: HEBO's ``py_best`` — the surrogate's predicted mean at the
            incumbent, in the same transformed space the surrogate was fit in.
        kappa: GP-UCB trade-off. Pass :func:`mace_kappa` to match HEBO.
        eps: Improvement offset on ``tau`` (HEBO's ``eps``, default 1e-4).
        seed: Seeds the uniform pick off the front. Vary per BO iteration.
    """

    def __init__(
        self,
        tau: float,
        kappa: float,
        eps: float = 1e-4,
        seed: int | None = None,
    ) -> None:
        self.tau = float(tau)
        self.kappa = float(kappa)
        self.eps = float(eps)
        self.seed = seed

    def objectives(self, X: torch.Tensor, surrogate: BaseSurrogate) -> np.ndarray:
        """Return the (m, 3) maximiser-aligned objective matrix (-lcb, logEI, logPI).

        Exposed separately from :meth:`__call__` so tests and diagnostics can
        inspect the front without triggering the stochastic pick.
        """
        mean, variance = surrogate.predict(X)
        mu = mean.detach().to(torch.float64)
        ps = variance.detach().to(torch.float64).clamp(min=torch.finfo(torch.float64).eps).sqrt()

        normed = (self.tau - self.eps - mu) / ps
        normal = torch.distributions.Normal(
            torch.zeros((), dtype=torch.float64), torch.ones((), dtype=torch.float64)
        )
        log_phi = normal.log_prob(normed)
        Phi = normal.cdf(normed)

        lcb = mu - self.kappa * ps
        EI = ps * (Phi * normed + log_phi.exp())
        PI = Phi

        # HEBO's asymptotic tail branch. In the far-negative tail EI and PI
        # underflow to 0 and their logs go to -inf; the approximations keep the
        # ordering there so the front is not polluted by a mass tie at zero.
        # (logEIapp needs |normed| > 1, which holds whenever normed <= -6.)
        log_EI_app = ps.log() - 0.5 * normed**2 - (normed**2 - 1.0).log()
        log_PI_app = -0.5 * normed**2 - (-normed).log() - _LOG_SQRT_2PI

        use_app = ~(
            (normed > -6.0) & torch.isfinite(EI.log()) & torch.isfinite(PI.log())
        ).reshape(-1)
        log_EI = torch.where(use_app, log_EI_app, EI.clamp(min=1e-300).log())
        log_PI = torch.where(use_app, log_PI_app, PI.clamp(min=1e-300).log())

        # Maximise (-lcb, logEI, logPI) == minimise HEBO's (lcb, -logEI, -logPI).
        return torch.stack([-lcb, log_EI, log_PI], dim=1).cpu().numpy()

    def __call__(self, X: torch.Tensor, surrogate: BaseSurrogate) -> torch.Tensor:
        F = self.objectives(X, surrogate)
        front = pareto_front_max(F)
        if len(front) > 1:
            rng = np.random.default_rng(self.seed)
            chosen = int(front[rng.integers(len(front))])
        else:
            chosen = int(front[0])

        out = torch.zeros(X.shape[0], dtype=torch.float64, device=X.device)
        out[chosen] = 1.0
        return out
