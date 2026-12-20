"""TabPFN + MACE, maximised by NSGA-II instead of one-shot Sobol.

The missing arm of the acquisition-factorial design. Every ``tabpfn_*_mace`` arm in
:mod:`mvbo.baselines.tabpfn_mace_baseline` draws **one** batched pool of 512
Sobol candidates and Pareto-picks off it -- a zeroth-order, one-shot search,
never NSGA-II. ``hebo_gp`` is the only arm anywhere in the corpus with a real
(iterated, population-based) acquisition maximiser, and it gets one only by
delegating to the external HEBO package. This module gives the frozen TabPFN
surrogate the same maximiser so the factor can finally be isolated:

    ``tabpfn_nsga2_mace`` vs ``tabpfn_int_turbo_mace``
        identical surrogate (frozen TabPFN), identical MACE acquisition (the
        SAME bar-quantile ``_mace_select`` formula, not the Gaussian
        mean/variance approximation ``mvbo.acquisitions.mace.MACE`` uses for
        the GP-side ``gp_warp_mace*`` arms -- see "Why bar-quantile MACE, not
        the Gaussian MACE class" below), identical int/Hamming trust region.
        ONLY the candidate-pool step differs: NSGA-II (pop=100, gen=100 --
        HEBO's own effort, ``hebo/optimizers/hebo.py:165``) evolving the same
        3-objective (EI, PI, UCB) front instead of one 512-point Sobol draw.

Cost, why this is a PILOT not the full run
-------------------------------------------
NSGA-II needs ``n_gen`` *sequential* batched surrogate calls per BO iteration
(one ``_bar_quantiles`` forward pass per generation, each scoring the whole
``pop``-sized population in ONE call) where the Sobol arms need one. A frozen
TabPFN re-encodes its whole conditioning context on every call, so this is
the expensive swap (~150 GPU-hours for the full 9-cell x 10-seed factorial,
not the originally-feared 750+). This module intentionally does NOT change
that batching: :func:`_nsga2_tr_front` calls the objective function once per
generation with the full population, matching
``mvbo.acquisitions.nsga2.nsga2_front``'s GP-side contract.

Why bar-quantile MACE, not the Gaussian MACE class
----------------------------------------------------
``mvbo.acquisitions.mace.MACE`` (used by ``gp_warp_mace*`` via
``mvbo.bo_loop``'s generic ``acquisition="mace"`` + ``candidate_sampler=
"nsga2"`` path) reads ``(mean, variance)`` off ``surrogate.predict()`` and
assumes a Gaussian posterior for its EI/PI closed forms. TabPFN's actual
predictive is a bar / Riemann distribution (PFNs4BO Appendix F); the existing
frozen ``tabpfn_*_mace`` arms deliberately avoid the Gaussian assumption by
reading EI/PI/UCB off the quantile grid directly (``_bar_quantiles`` +
``_mace_select`` in :mod:`tabpfn_mace_baseline`). Swapping to the Gaussian
MACE class here would silently change what "MACE" means for the FM arm and
break comparability with ``tabpfn_int_turbo_mace``/``tabpfn_marzouk_mace``/
``tabpfn_regime_mace``. This module therefore reuses (imports, never edits)
the exact bar-quantile machinery from the frozen module.

Trust-region fidelity -- a documented simplification
-------------------------------------------------------
``tabpfn_int_turbo_mace``'s Sobol pool (``_tr_candidates``) samples a random
subset of ``<= Lh`` integer/categorical dims to move per candidate (a genuine
Hamming-*ball* constraint) and a TuRBO box for continuous dims. NSGA-II here
searches a per-dimension BOX instead: continuous dims bounded by the same TR
box (``tr.cont_box``), integer/categorical dims bounded by the same
per-dimension step radius (``tr.step_radius``) around the incumbent level,
but with EVERY dimension free to move simultaneously (a superset of the
Hamming-ball neighbourhood, not an exact reproduction of it). This is a
strictly more thorough within-TR search, not a laxer one, and it is the
natural thing pymoo's mixed-variable ``Problem`` expresses; reproducing the
exact joint Hamming-ball constraint inside NSGA-II's variation operators
would need a custom mutation/crossover pair, out of scope for a wall-time
pilot. Flagged here rather than silently changed, per the PR-family lesson
that TR-fidelity mismatches are easy to introduce invisibly.

Frozen-module discipline
--------------------------
:mod:`mvbo.baselines.tabpfn_mace_baseline` is the cited, frozen corpus module
(``mvbo.acquisitions.nsga2`` already established the "must not be touched"
convention for this file). This module never edits it: it *subclasses*
``_TabPFNMACEBaseline`` for the shared unit-cube encode/decode + trust-region
+ surrogate-fit machinery, and *imports* (not duplicates) the private
``_bar_quantiles`` / ``_mace_kappa`` / ``_mace_select`` / TR helper functions,
which is read-only reuse, not a modification.
"""

from __future__ import annotations

import logging
import time
from typing import ClassVar

import numpy as np
import torch
from torch import Tensor

from mvbo.bo_loop import BOResult
from mvbo.utils.logging import log_final, log_init, log_iteration

from .tabpfn_mace_baseline import (
    _TabPFNMACEBaseline,
    _bar_quantiles,
    _center_of,
    _discrete_neighbors,
    _IntTR,
    _level_of,
    _mace_kappa,
    _mace_select,
    _snap_integer_dims,
    _sobol_unit,
    _tr_candidates,
)

_logger = logging.getLogger(__name__)


def _nsga2_tr_front(
    surrogate,
    center: np.ndarray,
    tr: _IntTR,
    card: list[float],
    best_f: float,
    kappa: float,
    pop: int,
    n_gen: int,
    seed: int,
):
    """Evolve MACE's (EI, PI, UCB) front with NSGA-II, restricted to the
    CURRENT trust region (see module docstring "Trust-region fidelity").

    Batches every generation's whole population into ONE ``_bar_quantiles``
    call (``n_gen`` sequential calls total, ``pop`` candidates each) -- the
    cost/affordability property the pilot exists to measure.

    Args:
        surrogate: fitted :class:`TabPFNSurrogate`.
        center: (dim,) unit-cube incumbent (the TR centre).
        tr: the running :class:`_IntTR` state (length + Hamming radius).
        card: cardinality list (``inf`` = continuous, else #levels K).
        best_f: MACE's ``tau`` -- standardised incumbent target.
        kappa: this iteration's adaptive GP-UCB coefficient.
        pop: population size (HEBO: 100).
        n_gen: generations (HEBO: 100).
        seed: pymoo RNG seed.

    Returns:
        (n_front, dim) unit-cube ndarray of non-dominated designs (snapped to
        the integer/categorical lattice), or ``None`` if pymoo returned no
        solution (caller falls back to a Sobol TR pool).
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

    dim = len(card)
    lo_box, hi_box = tr.cont_box(center)

    pvars: dict = {}
    int_windows: dict[int, tuple[int, int, int]] = {}  # j -> (lo_level, hi_level, K)
    for j, c in enumerate(card):
        if not np.isfinite(c):
            pvars[f"x{j}"] = Real(bounds=(float(lo_box[j]), float(hi_box[j])))
        else:
            K = int(c)
            cur_lev = _level_of(float(center[j]), K)
            r = tr.step_radius(K)
            lo_l, hi_l = max(0, cur_lev - r), min(K - 1, cur_lev + r)
            int_windows[j] = (lo_l, hi_l, K)
            pvars[f"x{j}"] = Integer(bounds=(lo_l, hi_l))

    def _rows_to_unit(rows) -> np.ndarray:
        if isinstance(rows, dict):
            rows = [rows]
        X = np.empty((len(rows), dim), dtype=np.float64)
        for r, row in enumerate(rows):
            for j in range(dim):
                v = float(row[f"x{j}"])
                if j in int_windows:
                    _, _, K = int_windows[j]
                    X[r, j] = _center_of(int(round(v)), K)
                else:
                    X[r, j] = v
        return X

    class _MaceTRProblem(Problem):
        def __init__(self) -> None:
            super().__init__(vars=pvars, n_obj=3, n_constr=0)

        def _evaluate(self, para, out, *args, **kwargs):
            X_unit = _rows_to_unit(para)
            Q = _bar_quantiles(surrogate, X_unit)
            # Identical formula to `_mace_select` -- MAXIMISE (EI, PI, UCB).
            EI = np.clip(Q - best_f, 0.0, None).mean(axis=1)
            PI = (Q > best_f).mean(axis=1)
            UCB = Q.mean(axis=1) + kappa * Q.std(axis=1)
            F = np.stack([EI, PI, UCB], axis=1)
            out["F"] = -F  # maximiser-aligned -> pymoo minimises

    problem = _MaceTRProblem()

    # pymoo 0.6's `Sampling.do` is `@default_random_state`-decorated: called
    # with no `random_state`/`seed` kwarg it builds `np.random.default_rng(None)`
    # -- OS entropy, NOT affected by `np.random.seed()`. Without passing
    # `random_state` explicitly here, the pre-`minimize()` sampling draw below
    # (which seeds the incumbent into the initial population) would be
    # non-reproducible at fixed `seed`, even though `minimize(..., seed=seed)`
    # itself pins the evolution that follows.
    sampling = MixedVariableSampling()
    init = sampling(problem, pop, random_state=np.random.default_rng(seed)).get("X")
    # Seed the incumbent into the initial population (HEBO's initial_suggest=best_x).
    row0: dict = {}
    for j in range(dim):
        if j in int_windows:
            _, _, K = int_windows[j]
            row0[f"x{j}"] = _level_of(float(center[j]), K)
        else:
            row0[f"x{j}"] = float(np.clip(center[j], lo_box[j], hi_box[j]))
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
    return _snap_integer_dims(_rows_to_unit(res.X), card)


def _x_proposed_extra(x) -> dict:
    """Flatten a proposal into per-dim ``x_proposed/dim*`` scalars for W&B.

    WITHOUT THIS THE ARM IS FEASIBILITY-UNCORRECTABLE, AND SILENTLY SO.
    ``recompute_feasible_ybest.py`` decodes each proposal from these columns to re-evaluate the
    RAW objective at points it can verify feasible. An arm that omits them is recorded as
    ``missing_cols`` in xpull_errors.csv, its runs are never evaluated, and the patch step
    writes NaN -- which downstream reads as "never found a feasible design".

    That misread nearly reached the paper on 2026-08-25: all 40 ``tpe`` runs on the constrained
    CPC cells came back NaN and a mechanism had been drafted to explain it before the error file
    was read. An audit that day found the same omission in three baselines at once
    (tabpfn_mace, tabpfn_nsga2_mace, pr) -- everything else already had it, and ``bo_loop``
    arms get it via ``build_step_diagnostics`` (utils/logging.py:178). Mirrors smac_baseline.py.
    """
    import torch as _t
    v = x.detach().flatten().tolist() if isinstance(x, _t.Tensor) else list(x)
    return {f"x_proposed/dim{j}": float(u) for j, u in enumerate(v)}


class TabPFNNSGA2MACEBaseline(_TabPFNMACEBaseline):
    """TabPFN + bar-quantile MACE, maximised by NSGA-II inside the int/Hamming TR.

    Pairs with ``tabpfn_int_turbo_mace``: identical surrogate, MACE formula
    and trust region; only the pool-generation step (NSGA-II vs 512-Sobol)
    differs. See the module docstring for the full design and the documented
    TR-fidelity simplification.
    """

    surrogate_label = "tabpfn_nsga2_mace"
    strategy = "int_turbo"  # candidate pool is NSGA-II here (see run());
                             # `strategy` is inherited metadata only, kept at
                             # the base TR (matches `TabPFNIntTuRBOMACEBaseline`).
    nsga2_pop: ClassVar[int] = 100
    nsga2_gens: ClassVar[int] = 100

    @property
    def name(self) -> str:
        return "tabpfn_nsga2_mace"

    def run(self) -> BOResult:
        """Same init/fit/log skeleton as ``_TabPFNMACEBaseline.run()``; only
        the candidate-pool + selection step is replaced (NSGA-II front instead
        of one Sobol-TR pool), and ``elapsed_iter_s`` plus the NSGA-II budget
        are logged every iteration -- exactly what the pilot measures."""
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        card, dim_info = self._build_card_and_bounds()
        dim = self.search_space.dim
        tr = _IntTR(dim, card)

        t_start = time.perf_counter()

        X_unit = _snap_integer_dims(_sobol_unit(self.n_init, dim, int(self.seed) + 1), card)
        X_rows: list[Tensor] = []
        y_vals: list[float] = []
        for i in range(self.n_init):
            x_orig = self._decode(X_unit[i], dim_info)
            X_rows.append(x_orig)
            y_vals.append(float(self.objective_fn(x_orig)))

        log_init(self.wandb_run, list(y_vals), elapsed_s=time.perf_counter() - t_start)

        y_best = min(y_vals)
        for it in range(self.n_iterations):
            iter_start = time.perf_counter()

            g = -np.asarray(y_vals, dtype=np.float64)
            gs, best_f = self._standardize_guard(g)
            surrogate = self._fit_surrogate(X_unit, gs)

            center = X_unit[int(np.argmax(g))]  # incumbent (== argmin y) in unit cube
            kappa = _mace_kappa(len(y_vals), dim)

            front = _nsga2_tr_front(
                surrogate=surrogate, center=center, tr=tr, card=card,
                best_f=best_f, kappa=kappa,
                pop=self.nsga2_pop, n_gen=self.nsga2_gens,
                seed=int(self.seed) + 21000 + it,
            )
            if front is None or front.shape[0] == 0:
                _logger.warning(
                    "NSGA-II returned no solution at iter %d; falling back to a Sobol TR pool.",
                    it,
                )
                front = _tr_candidates(center, tr, self.n_candidates, int(self.seed) + 1000 + it)

            neigh = _discrete_neighbors(center, card)
            pool = np.vstack([front, neigh]) if len(neigh) else front

            Q = _bar_quantiles(surrogate, pool)
            sel = _mace_select(Q, best_f, kappa, int(self.seed) + 11000 + it)

            x_unit_next = _snap_integer_dims(pool[sel], card).ravel()
            x_next = self._decode(x_unit_next, dim_info)
            y_next = float(self.objective_fn(x_next))

            improved = y_next < y_best - 1e-3 * max(1.0, abs(y_best))
            tr.update(improved)
            y_best = min(y_best, y_next)

            X_unit = np.vstack([X_unit, x_unit_next.reshape(1, -1)])
            X_rows.append(x_next)
            y_vals.append(y_next)

            log_iteration(
                run=self.wandb_run,
                iteration=it + 1,
                y_next=y_next,
                y_best=y_best,
                n_evals=self.n_init + it + 1,
                elapsed_s=time.perf_counter() - t_start,
                optimal_value=self.optimal_value,
                extra={
                    **_x_proposed_extra(x_next),
                    "tr_length": float(tr.length),
                    "tr_hamming": float(tr.Lh),
                    "mace_kappa": float(kappa),
                    "elapsed_iter_s": time.perf_counter() - iter_start,
                    "nsga2_pop": float(self.nsga2_pop),
                    "nsga2_gens": float(self.nsga2_gens),
                },
            )

        X_all = torch.stack(X_rows, dim=0)
        y_all = torch.tensor(y_vals, dtype=torch.float64)
        result = self._make_result(X_all, y_all)
        log_final(self.wandb_run, result, optimal_value=self.optimal_value)
        return result


__all__ = ["TabPFNNSGA2MACEBaseline"]
