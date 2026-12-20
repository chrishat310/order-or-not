"""GP + TuRBO trust region + Gaussian MACE — the missing GP-side partners of
``GP-TR-MACE`` and ``GP-NSGA-II-MACE`` in the paper's Table 1.

Two arms:

    ``gp_tr_mace``
        ``TuRBOBaseline`` (GP surrogate, TuRBO-1 trust region) with its
        in-TR acquisition swapped from qLogEI to HEBO's MACE ensemble
        (:class:`mvbo.acquisitions.mace.MACE`), scored on TuRBO's existing
        Sobol-in-TR candidate pool.
    ``gp_tr_mace_nsga2``
        ``gp_tr_mace`` with the candidate pool replaced: instead of one
        Sobol draw inside the trust region, NSGA-II (pop=100, gen=100 --
        HEBO's own effort, ``hebo/optimizers/hebo.py:165``) evolves MACE's
        3-objective front inside the SAME trust-region box.

The one-stage-contrast constraint these arms exist to satisfy
-----------------------------------------------------------------
Both arms are load-bearing for exactly two isolating contrasts in the paper:

    ``gp_tr_mace - turbo_gp``       isolates THE ENSEMBLE (MACE vs qLogEI).
    ``gp_tr_mace_nsga2 - gp_tr_mace`` isolates THE MAXIMISER (NSGA-II vs Sobol).

Either contrast is uninterpretable the moment anything else differs between
the two arms it subtracts. Concretely that means ``gp_tr_mace`` MUST reuse
``TuRBOBaseline``'s EXACT trust-region geometry -- the ARD-lengthscale-
weighted box, the incumbent centre, ``_project_to_grid``'s ordinal rounding
of integer AND categorical dims, the shrink/expand schedule -- with no
deviation. This module therefore extends ``TuRBOBaseline`` in place
(``turbo_baseline.py``'s ``_tr_candidate_pool``/``_generate_in_tr``) rather
than reimplementing a trust region here, and everything in this file that
touches TR geometry either calls back into that shared code
(``TuRBOBaseline._normalize``/``_denormalize``, and a ``project_fn`` bound to
the instance's own ``_project_to_grid``) or is handed pre-computed TR-box
edges (``lo_n``/``hi_n``/``centre``) rather than recomputing them.

This is why ``gp_tr_mace_nsga2`` does NOT reuse ``_IntTR`` / the Hamming-ball
trust region from :mod:`mvbo.baselines.tabpfn_nsga2_mace_baseline`: that is a
DIFFERENT trust-region parameterisation (a discrete Hamming-ball radius on
ordinal/categorical dims vs TuRBO's continuous-relaxation-then-round box).
Borrowing it here would silently bundle a TR change into the "maximiser
only" contrast above and make the resulting number uninterpretable -- see
:mod:`mvbo.acquisitions.mace`'s module docstring for the general failure
mode ("Why this arm exists": a contrast that bundles the ensemble, the
maximiser, and the surrogate all at once is exactly what these two arms are
built to avoid repeating).

What "isolates THE MAXIMISER" actually means: class + budget, not class alone
-------------------------------------------------------------------------------
``gp_tr_mace_nsga2`` runs NSGA-II at HEBO's own effort, ``pop=100, n_gen=100``
(``hebo/optimizers/hebo.py:165``) -- kept deliberately, NOT reduced to match
Sobol's per-iteration cost. That means the ``gp_tr_mace_nsga2 - gp_tr_mace``
contrast confounds the maximiser's CLASS (NSGA-II vs Sobol) with its BUDGET
(far more sequential surrogate calls and candidate rows). Measured cost per
BO iteration, as (sequential surrogate calls, candidate rows) -- see the
``resolve_arm`` comment block in ``cluster/sweeps/run_acq_factorial_pool.sh``
(around lines 88-101), which this table is copied from:

    Sobol arms             (  1,  2000)
    tabpfn_*_mace          (  1,   512)
    NSGA-II pop100 gen100  (101, 10002)   <- HEBO's actual setting
    NSGA-II pop100 gen 20  ( 21,  2002)   <- row-matched to Sobol

That script's ``bo_loop``-side equivalent (``gp_warp_mace_nsga2 -
gp_warp_mace``) has EXACTLY this same confound, and a
``gp_warp_mace_nsga2_matched`` arm exists there specifically to split it
into "class, budget held fixed" and "budget, class held fixed" pieces. This
module does NOT add a budget-matched sibling here, on purpose: the PFN-side
partner this arm mirrors, ``tabpfn_nsga2_mace``
(:mod:`mvbo.baselines.tabpfn_nsga2_mace_baseline`), also runs NSGA-II at
``pop=100, n_gen=100`` against ``tabpfn_int_turbo_mace``'s 512-row Sobol
pool -- the identical class+budget bundle, unmatched. Reducing
``gp_tr_mace_nsga2``'s budget to isolate the maximiser class cleanly on the
GP side would break that mirror and invalidate the cross-side (GP vs PFN)
double difference the paper's Table 4 relies on. So: read
``gp_tr_mace_nsga2 - gp_tr_mace`` as "maximiser class *and* effort", not
"maximiser class alone" -- and read it side-by-side with
``tabpfn_nsga2_mace - tabpfn_int_turbo_mace``, which carries the same
bundling by the same amount, so the DOUBLE difference (GP contrast minus PFN
contrast) still isolates surrogate-dependence of the class+budget swap even
though neither single-sided contrast isolates class alone.

The sign convention that must not get flipped
-------------------------------------------------
:class:`mvbo.acquisitions.mace.MACE` assumes a MINIMISATION predictive
space: ``surrogate.predict(X) -> (mean, variance)`` with lower ``mean``
better, and its EI/PI closed forms are built on
``normed = (tau - eps - mu) / ps``. But ``TuRBOBaseline`` fits its GP on
``-y`` -- a MAXIMISATION space (see ``turbo_baseline._generate_in_tr``'s
"The GP was fit on -y (maximisation)" comment). :class:`_GPMinAdapter` below
is the one piece of code that reconciles the two conventions, by sign-
flipping the GP's posterior mean back to minimisation units before handing
it to MACE. Gate 3 of this arm's verification exists specifically to pin
that sign the right way round, because a flipped sign produces a *plausible*
monotone ``y_best`` trace while silently turning the arm into a worst-point
seeker (see the class docstring below).
"""

from __future__ import annotations

import logging

import numpy as np
import torch
from torch import Tensor

from mvbo.acquisitions.mace import MACE, mace_kappa

from .turbo_baseline import TuRBOBaseline

_logger = logging.getLogger(__name__)

__all__ = [
    "GPTRMACEBaseline",
    "GPTRMACENSGA2Baseline",
    "mace_select_gp",
    "nsga2_gp_tr_front",
]


class _GPMinAdapter:
    """Wraps a fitted GP (trained on ``-y``, maximisation) so it satisfies
    :class:`mvbo.acquisitions.mace.MACE`'s ``surrogate.predict(X) -> (mean,
    variance)`` contract in MINIMISATION units, exactly like every other
    surrogate ``MACE`` is used against (``mvbo.surrogates.gp_surrogate.
    GPSurrogate.predict`` returns the same sign convention on a GP fit
    directly on ``y``).

    ``X`` must already be in the NORMALISED ``[0, 1]^d`` space the wrapped GP
    was fit in -- the same convention ``TuRBOBaseline._generate_in_tr`` uses
    for ``Xn_cand_proj`` and ``gp.posterior(...)`` elsewhere in that module.

    THE SIGN FLIP BELOW (``mean_min = -posterior.mean``) IS THE MOST LIKELY
    BUG SITE IN THIS ARM. Get it backwards and MACE starts preferring points
    the GP predicts to be WORSE (in true objective units) -- and because
    ``y_best`` bookkeeping in ``TuRBOBaseline.run()`` always tracks the true
    running minimum regardless of what the acquisition proposed, a handful of
    lucky Sobol-tail draws is enough to keep ``y_best`` monotone non-
    increasing even while the acquisition itself is anti-selecting. A
    monotone trace is therefore NOT evidence this sign is correct; see this
    arm's gate 3 for the actual proof (compare against ``gp.posterior(x)
    .mean`` directly, and check MACE picks the lower-objective candidate on a
    controlled pair).
    """

    def __init__(self, gp) -> None:
        self.gp = gp

    def predict(self, X: Tensor) -> tuple[Tensor, Tensor]:
        with torch.no_grad():
            posterior = self.gp.posterior(X)
            mean_min = -posterior.mean.squeeze(-1).detach().to(torch.float64)
            variance = posterior.variance.squeeze(-1).detach().to(torch.float64)
        return mean_min, variance


def _mace_tau_kappa(gp, centre: Tensor, n_obs: int, dim: int) -> tuple[float, float]:
    """HEBO's ``py_best`` (``tau``) and adaptive GP-UCB ``kappa``, both
    computed once from the incumbent / observation count so
    :func:`mace_select_gp` and :func:`nsga2_gp_tr_front` score against the
    identical target on a given iteration (mirrors ``mvbo.bo_loop``'s
    ``acquisition == "mace"`` branch: ``tau`` = the surrogate's PREDICTED
    mean at the incumbent, in minimisation units -- never ``y_obs.min()``,
    which HEBO computes and then deliberately discards; see
    ``mvbo.acquisitions.mace``'s module docstring).

    ``centre`` must be the NORMALISED incumbent location (``Xn_obs[best_idx]``
    from ``TuRBOBaseline._tr_candidate_pool``), matching the space the GP was
    fit in.
    """
    adapter = _GPMinAdapter(gp)
    with torch.no_grad():
        tau_mean, _ = adapter.predict(centre.unsqueeze(0))
    tau = float(tau_mean.reshape(-1)[0])
    kappa = mace_kappa(n_obs, dim)
    return tau, kappa


def mace_select_gp(
    gp, Xn_cand: Tensor, y_obs: Tensor, centre: Tensor, dim: int, seed: int,
) -> int:
    """Pareto-pick MACE's choice off a candidate pool, GP path.

    Args:
        gp: fitted BoTorch GP (trained on ``-y``; see :class:`_GPMinAdapter`).
        Xn_cand: (m, d) candidate pool, NORMALISED ``[0, 1]^d`` space (e.g.
            ``TuRBOBaseline._generate_in_tr``'s ``Xn_cand_proj``, or an
            NSGA-II front normalised the same way).
        y_obs: (n,) observed objective values in raw minimisation units --
            used only for ``n_obs = y_obs.shape[0]`` (HEBO's ``kappa``
            schedule needs the observation count, not the values; ``tau``
            comes from the surrogate, not from ``y_obs`` -- see
            :func:`_mace_tau_kappa`).
        centre: (d,) NORMALISED incumbent location, used to evaluate ``tau``.
        dim: search-space dimensionality (HEBO's ``kappa`` schedule depends
            on it).
        seed: seeds MACE's uniform pick when the Pareto front has >1 point.

    Returns:
        Index into ``Xn_cand`` of MACE's selected candidate.
    """
    tau, kappa = _mace_tau_kappa(gp, centre, int(y_obs.shape[0]), dim)
    adapter = _GPMinAdapter(gp)
    acq = MACE(tau=tau, kappa=kappa, seed=seed)
    # MACE returns a one-hot indicator over the candidate batch (set-relative
    # acquisition -- see mace.py's class docstring); argmax recovers its pick.
    result = acq(Xn_cand, adapter)
    return int(result.argmax())


def nsga2_gp_tr_front(
    gp,
    bounds: Tensor,
    lo_n: Tensor,
    hi_n: Tensor,
    centre: Tensor,
    integer_dims: list[int],
    categorical_dims: list[int],
    tau: float,
    kappa: float,
    project_fn,
    pop: int,
    n_gen: int,
    seed: int,
) -> Tensor | None:
    """Evolve the Gaussian MACE front with NSGA-II, restricted to the CURRENT
    TuRBO trust-region box -- the ``gp_tr_mace_nsga2`` candidate-pool step.

    Generalises the PATTERN of ``_nsga2_tr_front`` in
    :mod:`mvbo.baselines.tabpfn_nsga2_mace_baseline` (mixed-variable pymoo
    setup, incumbent seeding, the ``random_state``-pinned sampling draw) onto
    TuRBO's geometry instead of the Hamming-ball ``_IntTR``: the pymoo
    variable bounds come from ``[lo_n, hi_n]`` (the SAME TR box
    ``TuRBOBaseline._tr_candidate_pool`` computes for the Sobol pool) mapped
    to original space via ``TuRBOBaseline._denormalize``, with integer AND
    categorical dims rounded to the nearest lattice level in that window --
    matching TuRBO's own ordinal treatment, not a Hamming-ball neighbourhood.
    The objective is the actual Gaussian MACE formula
    (``MACE(...).objectives``), not HEBO/TabPFN's bar-quantile approximation.

    Args:
        gp: fitted BoTorch GP (trained on ``-y``; see :class:`_GPMinAdapter`).
        bounds: (2, d) ORIGINAL-space [lower; upper] bounds
            (``TuRBOBaseline._build_bounds_and_dim_info``'s output).
        lo_n, hi_n: (d,) NORMALISED trust-region box edges, as returned by
            ``TuRBOBaseline._tr_candidate_pool``.
        centre: (d,) NORMALISED incumbent location (TR centre), seeded into
            the initial population (HEBO's ``initial_suggest=best_x``).
        integer_dims, categorical_dims: dimension indices rounded to the
            lattice -- both, matching ``TuRBOBaseline._project_to_grid``.
        tau, kappa: MACE's target and GP-UCB coefficient for this iteration
            (share these with :func:`mace_select_gp` via
            :func:`_mace_tau_kappa` so the final pick scores against the same
            target the front was evolved against).
        project_fn: callable ``(m, d) Tensor -> (m, d) Tensor`` that grid-
            projects a batch of ORIGINAL-space points -- pass the caller's
            bound ``self._project_to_grid`` (with ``integer_dims``/
            ``categorical_dims``/``bounds`` closed over) so the final
            projection is byte-identical to TuRBO's own, not a reimplemented
            copy.
        pop, n_gen: population size / generations (HEBO's own effort: 100,
            100 -- ``hebo/optimizers/hebo.py:165``).
        seed: pymoo RNG seed.

    Returns:
        (n_front, d) ORIGINAL-space, grid-projected tensor of non-dominated
        designs, or ``None`` if pymoo returned no solution (the caller falls
        back to the Sobol TR pool, exactly like ``_nsga2_tr_front``'s caller
        in ``tabpfn_nsga2_mace_baseline.py``).
    """
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.mixed import (
        MixedVariableDuplicateElimination,
        MixedVariableMating,
        MixedVariableSampling,
    )
    from pymoo.core.population import Population
    from pymoo.core.problem import Problem
    from pymoo.core.variable import Integer, Real
    from pymoo.optimize import minimize

    d = bounds.shape[1]
    lo_orig = TuRBOBaseline._denormalize(lo_n, bounds)
    hi_orig = TuRBOBaseline._denormalize(hi_n, bounds)
    centre_orig = TuRBOBaseline._denormalize(centre, bounds)
    rounded_dims = set(integer_dims) | set(categorical_dims)

    pvars: dict = {}
    var_bounds: dict[int, tuple[float, float]] = {}
    for j in range(d):
        lo_j, hi_j = float(lo_orig[j]), float(hi_orig[j])
        if hi_j < lo_j:
            lo_j, hi_j = hi_j, lo_j
        if j in rounded_dims:
            glo = int(round(float(bounds[0, j])))
            ghi = int(round(float(bounds[1, j])))
            lo_i = max(glo, min(int(round(lo_j)), ghi))
            hi_i = max(glo, min(int(round(hi_j)), ghi))
            if hi_i < lo_i:
                lo_i, hi_i = hi_i, lo_i
            pvars[f"x{j}"] = Integer(bounds=(lo_i, hi_i))
            var_bounds[j] = (float(lo_i), float(hi_i))
        else:
            pvars[f"x{j}"] = Real(bounds=(lo_j, hi_j))
            var_bounds[j] = (lo_j, hi_j)

    def _rows_to_X(rows) -> Tensor:
        if isinstance(rows, dict):
            rows = [rows]
        arr = np.empty((len(rows), d), dtype=np.float64)
        for r, row in enumerate(rows):
            for j in range(d):
                arr[r, j] = float(row[f"x{j}"])
        return torch.tensor(arr, dtype=torch.float64)

    adapter = _GPMinAdapter(gp)

    class _MaceGPTRProblem(Problem):
        def __init__(self) -> None:
            super().__init__(vars=pvars, n_obj=3, n_constr=0)

        def _evaluate(self, para, out, *args, **kwargs):
            X_orig = _rows_to_X(para)
            Xn = TuRBOBaseline._normalize(X_orig, bounds)
            F = MACE(tau=tau, kappa=kappa, seed=seed).objectives(Xn, adapter)
            out["F"] = -F  # maximiser-aligned -> pymoo minimises

    problem = _MaceGPTRProblem()

    # pymoo 0.6's `Sampling.do` is `@default_random_state`-decorated: called
    # with no `random_state`/`seed` kwarg it builds `np.random.default_rng(None)`
    # -- OS entropy, NOT affected by `np.random.seed()`. Without passing
    # `random_state` explicitly here, this pre-`minimize()` sampling draw
    # (which seeds the incumbent into the initial population below) would be
    # non-reproducible at fixed `seed`, even though `minimize(..., seed=seed)`
    # itself pins the evolution that follows. Same discipline as
    # `_nsga2_tr_front` in tabpfn_nsga2_mace_baseline.py.
    sampling = MixedVariableSampling()
    init = sampling(problem, pop, random_state=np.random.default_rng(seed)).get("X")

    # Seed the incumbent into the initial population (HEBO's initial_suggest=best_x).
    row0: dict = {}
    for j in range(d):
        v = float(centre_orig[j])
        lo_b, hi_b = var_bounds[j]
        v = min(max(v, lo_b), hi_b)
        row0[f"x{j}"] = int(round(v)) if j in rounded_dims else v
    init[0] = row0
    sampling = Population.new("X", init)

    algo = NSGA2(
        pop_size=pop,
        sampling=sampling,
        mating=MixedVariableMating(eliminate_duplicates=MixedVariableDuplicateElimination()),
        eliminate_duplicates=MixedVariableDuplicateElimination(),
    )
    res = minimize(problem, algo, ("n_gen", n_gen), seed=seed, verbose=False)
    if res.X is None:
        return None
    return project_fn(_rows_to_X(res.X))


class GPTRMACEBaseline(TuRBOBaseline):
    """``gp_tr_mace``: TuRBO's GP + trust region, MACE instead of qLogEI.

    Reuses ``TuRBOBaseline._generate_in_tr`` and ``_tr_candidate_pool``
    UNCHANGED (only ``acq = "mace"`` differs) -- the TR geometry, the Sobol
    candidate pool, the shrink/expand schedule are byte-identical to
    ``turbo_gp``. The ONLY difference from ``turbo_gp`` is the selection rule
    scoring that pool: HEBO's MACE ensemble (:mod:`mvbo.acquisitions.mace`)
    in place of qLogEI. This is deliberate -- see the module docstring's
    "one-stage-contrast constraint": ``gp_tr_mace - turbo_gp`` is meant to
    isolate the ensemble alone.
    """

    surrogate_label = "gp_tr_mace"
    surrogate_kind = "gp"
    acq = "mace"

    @property
    def name(self) -> str:
        return "gp_tr_mace"


class GPTRMACENSGA2Baseline(GPTRMACEBaseline):
    """``gp_tr_mace_nsga2``: ``gp_tr_mace`` with an NSGA-II candidate pool.

    Only ``_generate_in_tr`` is overridden, and only its candidate-pool step:
    the TR box still comes from ``_tr_candidate_pool`` (identical geometry to
    ``gp_tr_mace``/``turbo_gp``), but instead of scoring that method's Sobol
    draw directly, :func:`nsga2_gp_tr_front` evolves the Gaussian MACE front
    inside the SAME box (falling back to the Sobol pool if pymoo returns no
    solution), and :func:`mace_select_gp` picks off whichever pool resulted.
    Deliberate -- see the module docstring: ``gp_tr_mace_nsga2 - gp_tr_mace``
    is meant to isolate the maximiser, at HEBO's own pop=100/gen=100 effort
    (class AND budget, not class alone -- see the module docstring's
    "What isolates THE MAXIMISER actually means" section for why that is the
    intended reading, matching the PFN-side ``tabpfn_nsga2_mace`` mirror).
    """

    surrogate_label = "gp_tr_mace_nsga2"
    nsga2_pop: int = 100
    nsga2_gens: int = 100

    @property
    def name(self) -> str:
        return "gp_tr_mace_nsga2"

    def _generate_in_tr(
        self, gp, X_obs: Tensor, y_obs: Tensor, bounds: Tensor,
        length: float, integer_dims: list[int], categorical_dims: list[int],
    ) -> Tensor:
        d = bounds.shape[1]
        X_cand, lo_n, hi_n, centre = self._tr_candidate_pool(
            gp, X_obs, y_obs, bounds, length, integer_dims, categorical_dims,
        )
        n_obs = int(y_obs.shape[0])
        seed = int(self.seed) + n_obs
        tau, kappa = _mace_tau_kappa(gp, centre, n_obs, d)

        front = nsga2_gp_tr_front(
            gp=gp, bounds=bounds, lo_n=lo_n, hi_n=hi_n, centre=centre,
            integer_dims=integer_dims, categorical_dims=categorical_dims,
            tau=tau, kappa=kappa,
            project_fn=lambda X: self._project_to_grid(
                X, integer_dims, categorical_dims, bounds,
            ),
            pop=self.nsga2_pop, n_gen=self.nsga2_gens, seed=seed,
        )
        if front is None or front.shape[0] == 0:
            _logger.warning(
                "NSGA-II returned no solution for gp_tr_mace_nsga2 at "
                "n_obs=%d; falling back to the Sobol TR pool.", n_obs,
            )
            front = X_cand

        Xn_front = self._normalize(front, bounds)
        best = mace_select_gp(gp, Xn_front, y_obs, centre, dim=d, seed=seed)
        return front[best]
