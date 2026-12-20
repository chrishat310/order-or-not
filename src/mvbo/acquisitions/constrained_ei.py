"""Constrained Expected Improvement ("CEI-lite") — feasibility-weighted EI.

    CEI(x) = EI_objective(x) * prod_j P(g_j(x) <= 0)

Each per-constraint feasibility probability is read off a Gaussian predictive,
P(g_j <= 0) = Phi( (0 - mu_j(x)) / sigma_j(x) ), where mu_j/sigma_j are one
constraint surrogate's posterior mean/std (Schonlau, Welch & Jones 1998;
Gardner et al. 2014). The base EI factor wraps the SAME `ExpectedImprovement`
object the plain "ei" acquisition uses (bar-exact for TabPFN, Gaussian for
GP) — CEI only multiplies it by the feasibility-probability product, so on an
unconstrained problem (no constraint models) it is a pure pass-through and
reduces exactly to plain EI.

Milestone 1 scope: the constraint surrogates are always `GPSurrogate`
(`mvbo.surrogates.gp_surrogate.GPSurrogate`), fit in `bo_loop.py` on the same
transformed X the objective surrogate sees. See `bo_loop.BayesianOptimizationLoop`
for the fitting/dispatch side of this file.
"""

from __future__ import annotations

import torch

from mvbo.acquisitions.ei import ExpectedImprovement

# Floor on the constraint predictive std, to avoid a division-by-zero blowup
# in z = (0 - mu) / sigma when a constraint surrogate reports near-zero
# variance (e.g. at a training point).
_SIGMA_FLOOR = 1e-6


class _StandardizedConstraintModel:
    """Wraps a surrogate fitted on a per-column-standardised constraint target,
    exposing ``.predict(X) -> (mean, var)`` in the ORIGINAL (raw) constraint
    units. `ConstrainedExpectedImprovement` needs mu_j/sigma_j of the RAW
    g_j(x) (the threshold it tests against is the fixed constant 0), so the
    standardisation used to fit the surrogate (same convention as the `y`
    output transform) must be undone before the feasibility probability is
    computed.
    """

    def __init__(self, surrogate, mean: float, std: float) -> None:
        self.surrogate = surrogate
        self.mean = float(mean)
        self.std = float(std)

    def predict(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu_std, var_std = self.surrogate.predict(X)
        mean_raw = mu_std * self.std + self.mean
        var_raw = var_std * (self.std**2)
        return mean_raw, var_raw


def feasibility_probability(X: torch.Tensor, constraint_models: list) -> torch.Tensor:
    """The feasibility-probability product ``prod_j P(g_j(x) <= 0)``.

    Each factor is read off one constraint model's Gaussian predictive,
    ``P(g_j <= 0) = Phi((0 - mu_j(x)) / sigma_j(x))`` (Schonlau, Welch &
    Jones 1998; Gardner et al. 2014). This is the single source of truth for
    the CEI feasibility weight -- both `ConstrainedExpectedImprovement.__call__`
    (Milestone 1, GP-surrogate arm) and the TuRBO-TabPFN CEI arm (Milestone 2,
    `mvbo.baselines.turbo_baseline`) call this instead of re-deriving it.

    Args:
        X: (n, d) points to score, in whatever space `constraint_models`
            were fit on (raw or normalised -- caller's responsibility to
            match).
        constraint_models: one fitted model per constraint column, each
            exposing `.predict(X) -> (mean, var)` in the constraint's RAW
            units -- typically `_StandardizedConstraintModel` instances.

    Returns:
        (n,) tensor of ones when `constraint_models` is empty (pure
        pass-through), else the (n,) feasibility-probability product.
    """
    if not constraint_models:
        return torch.ones(X.shape[0], dtype=torch.float64)

    normal = torch.distributions.Normal(0.0, 1.0)
    pf = None
    for model in constraint_models:
        mu, var = model.predict(X)
        sigma = var.clamp(min=_SIGMA_FLOOR**2).sqrt().to(torch.float64)
        z = (0.0 - mu.to(torch.float64)) / sigma
        term = normal.cdf(z)
        pf = term if pf is None else pf * term
    return pf


class ConstrainedExpectedImprovement:
    """Feasibility-weighted EI: wraps a base EI and a list of per-constraint
    surrogate models (one per column of `bo_loop._G_all`, same column order).

    Convention: minimisation, `g_j(x) <= 0` feasible (matches
    `_BocodeAdapter` / `SpeedReducerCanonical`'s constraint sign convention
    throughout the repo).
    """

    def __init__(self, base_ei: ExpectedImprovement, constraint_models: list) -> None:
        """
        Args:
            base_ei: an `ExpectedImprovement` instance already constructed
                with the correct incumbent (see `feasible_incumbent`).
            constraint_models: one fitted model per constraint column, each
                exposing `.predict(X) -> (mean, var)` (the same interface as
                any `BaseSurrogate`) in the constraint's RAW units --
                typically `_StandardizedConstraintModel` instances.
        """
        self.base_ei = base_ei
        self.constraint_models = list(constraint_models)

    def __call__(self, X: torch.Tensor, surrogate) -> torch.Tensor:
        ei = self.base_ei(X, surrogate).to(torch.float64)
        if not self.constraint_models:
            # No constraint models (defensive fallback) -- pure pass-through.
            return ei
        return ei * feasibility_probability(X, self.constraint_models)


def feasible_incumbent(y: torch.Tensor, G_all: torch.Tensor | None) -> float:
    """The EI incumbent (`best_f`): the best `y` among FEASIBLE points if any
    exist, else the best `y` overall (standard constrained-EI convention --
    the "best-penalised point" fallback, since `y` here is whatever the
    caller is optimising, already including the quadratic penalty for
    infeasible points).

    `y` and `G_all` must be row-aligned (same evaluation order); `G_all` is
    read in RAW units (`_G_all` from `bo_loop`), feasibility = all columns <= 0.
    """
    if G_all is None or G_all.numel() == 0:
        return float(y.min())
    feasible_mask = (G_all <= 0).all(dim=-1)
    if bool(feasible_mask.any()):
        return float(y[feasible_mask].min())
    return float(y.min())


__all__ = [
    "ConstrainedExpectedImprovement",
    "feasibility_probability",
    "feasible_incumbent",
    "_StandardizedConstraintModel",
]
