"""TabPFN + MACE-acquisition trust-region baselines for mixed-variable BO.

Three foundation-model BO methods that pair a frozen TabPFN surrogate with the
HEBO-style **MACE** acquisition ensemble and a discrete-aware trust region:

    tabpfn_marzouk_mace    -- MACE + certified-rank active-subspace TR.
    tabpfn_int_turbo_mace  -- MACE + integer/Hamming TR + discrete local search.
    tabpfn_regime_mace     -- MACE + auto-router over the two strategies above,
                              keyed on integer cardinality.

## MACE (Multi-objective ACquisition Ensemble)

Rather than committing to a single acquisition, MACE jointly Pareto-optimises
Expected Improvement, Probability of Improvement, and an adaptive GP-UCB, and
recommends a point off the non-dominated front. This avoids the well-known
failure modes of any one acquisition (EI's myopia, UCB's tuning sensitivity).
Here the three objectives are read from TabPFN's predictive **quantiles** (the
bar / Riemann distribution, PFNs4BO Appendix F) so no Gaussian assumption is
made on the surrogate posterior, and the GP-UCB coefficient ``kappa`` follows
HEBO's adaptive schedule. Faithful pool-based port of HEBO's ``MACE`` (which
minimises ``(LCB, -logEI, -logPI)`` and recommends off the Pareto front).

## Trust regions

The continuous block uses a TuRBO-1 box; the integer/categorical block uses a
Casmopolitan-style Hamming/ordinal trust region with explicit single-step
neighbour local search, so discrete dims are searched on their lattice rather
than as floor-quantised continuous values. The ``marzouk`` variant additionally
restricts continuous perturbations to a **certified-rank active subspace**: it
estimates the surrogate-gradient second-moment matrix and picks the rank by the
Zahm-Marzouk tail-eigenvalue stopping rule (a principled replacement for a fixed
subspace dimension).

Convention: minimisation (matches :class:`mvbo.bo_loop.BOResult`). Internally the
surrogate is fit on standardised *negated* objective values ``g = -y`` so the
MACE ensemble runs in the maximisation formulation it was derived in; the
selected point is decoded back to the original mixed-variable space before the
objective is evaluated. The incumbent passed to the acquisition and the targets
the surrogate is fit on are kept in a **single** standardised space, asserted
each iteration (no normalised-fit / raw-incumbent mismatch).

References:
  Cowen-Rivers, Lyu, Tutunov, et al., "HEBO: Pushing the Limits of Sample-
    Efficient Hyper-parameter Optimisation", JAIR 2022 — the MACE acquisition
    ensemble and the adaptive GP-UCB ``kappa`` schedule.
  Zahm, Cui, Law, Spantini, Marzouk, "Certified dimension reduction in nonlinear
    Bayesian inverse problems", Math. Comp. 2022 — the active-subspace
    tail-eigenvalue certified-rank rule.
  Eriksson, Pearce, Gardner, Turner, Poloczek, "Scalable Global Optimization via
    Local Bayesian Optimization", NeurIPS 2019 — the TuRBO-1 trust region.
  Wan, Nguyen, Ha, et al., "Think Global and Act Local: Bayesian Optimisation
    over High-Dimensional Categorical and Mixed Search Spaces", ICML 2021 —
    Casmopolitan's Hamming trust region for discrete dims.
  Hollmann, Müller, et al., "Accurate predictions on small data with a tabular
    foundation model", Nature 2025 — TabPFN.

Contributed by Rosen's autoresearch program.
"""

from __future__ import annotations

import itertools
import logging
import math
import time
from typing import Callable, ClassVar

import numpy as np
import torch
from torch import Tensor

from mvbo.bo_loop import BOResult
from mvbo.surrogates.tabpfn_surrogate import TabPFNSurrogate
from mvbo.utils.logging import log_final, log_init, log_iteration

from .base import BaseBaseline

_logger = logging.getLogger(__name__)

# Uniform alpha grid (midpoint rule) for the Riemann quantiles read off TabPFN.
_AGRID = ((np.arange(1, 101) - 0.5) / 100.0).astype(np.float64)


# ---------------------------------------------------------------------------
# Unit-cube integer encode / decode (single source of truth).
#
# Every method searches in the unit cube [0, 1]^d; integer and categorical dims
# of cardinality K map to K level-centres via
#     level_of(u, K)  = clamp(floor(u * K), 0, K - 1)        unit -> level
#     center_of(l, K) = (l + 0.5) / K                        level -> unit
# so floor(center_of(l, K) * K) == l (no aliasing). Continuous dims carry K=inf.
# ---------------------------------------------------------------------------
def _level_of(u: float, K: int) -> int:
    return int(min(max(int(math.floor(u * K)), 0), K - 1))


def _center_of(level: int, K: int) -> float:
    return (level + 0.5) / K


def _int_dims_of(card: list[float]) -> list[int]:
    return [j for j, c in enumerate(card) if np.isfinite(c)]


def _cont_dims_of(card: list[float]) -> list[int]:
    return [j for j, c in enumerate(card) if not np.isfinite(c)]


def _snap_integer_dims(X: np.ndarray, card: list[float]) -> np.ndarray:
    """Snap every integer/categorical dim of X (unit cube) to its level centre.

    Continuous dims untouched. Idempotent. This is the canonical representation
    we store and fit the surrogate on, so the surrogate sees consistent grid
    coordinates.
    """
    X = np.array(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[None, :]
    for j, c in enumerate(card):
        if np.isfinite(c):
            K = int(c)
            lev = np.clip(np.floor(X[:, j] * K).astype(int), 0, K - 1)
            X[:, j] = (lev + 0.5) / K
    return X


def _sobol_unit(n: int, dim: int, seed: int) -> np.ndarray:
    """n Sobol points in the unit cube [0, 1]^dim as float64 numpy."""
    from torch.quasirandom import SobolEngine

    eng = SobolEngine(dimension=dim, scramble=True, seed=int(seed))
    return eng.draw(n).double().numpy()


# ---------------------------------------------------------------------------
# Trust region: continuous TuRBO box (length L) + integer Hamming radius (Lh).
# Mirrors TuRBOBaseline's success/failure schedule; the Hamming side grows and
# shrinks with the continuous side (Casmopolitan).
# ---------------------------------------------------------------------------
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


class _IntTR:
    L0, LMIN, LMAX = 0.8, 0.5 ** 7, 1.6
    SUCC_TOL = 10
    HAMMING_CAP = 4

    def __init__(self, dim: int, card: list[float]) -> None:
        self.dim = dim
        self.card = card
        self.int_dims = _int_dims_of(card)
        self.cont_dims = _cont_dims_of(card)
        self.length = self.L0
        self.succ = 0
        self.fail = 0
        self.fail_tol = max(4, int(math.ceil(dim / 3)))
        self.Lh0 = min(len(self.int_dims), self.HAMMING_CAP) if self.int_dims else 0
        self.Lh = self.Lh0

    def cont_box(self, center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lo = np.clip(center - self.length / 2.0, 0.0, 1.0)
        hi = np.clip(center + self.length / 2.0, 0.0, 1.0)
        return lo, hi

    def step_radius(self, K: int) -> int:
        """Ordinal step radius for an integer dim of cardinality K at the current
        TR length. Binary (K=2) -> 1 (flip); high card -> scales with L."""
        return max(1, int(round(self.length * (K - 1) / 2.0)))

    def update(self, improved: bool) -> None:
        if improved:
            self.succ += 1
            self.fail = 0
        else:
            self.fail += 1
            self.succ = 0
        if self.succ >= self.SUCC_TOL:
            self.length = min(self.length * 2.0, self.LMAX)
            if self.int_dims:
                self.Lh = min(self.Lh * 2, len(self.int_dims))
            self.succ = 0
        elif self.fail >= self.fail_tol:
            self.length = self.length / 2.0
            if self.int_dims:
                self.Lh = max(1, self.Lh // 2)
            self.fail = 0
            if self.length < self.LMIN:  # restart
                self.length = self.L0
                self.Lh = self.Lh0


def _tr_candidates(center: np.ndarray, tr: _IntTR, n_cand: int, seed: int) -> np.ndarray:
    """n_cand candidates inside the TR. Continuous dims: TuRBO box Sobol. Integer
    dims: change <= Lh dims (Hamming ball), each by an ordinal step <= step_radius,
    snap to level centres; unchanged dims keep the incumbent level."""
    card = tr.card
    rng = np.random.default_rng(seed)
    X = np.tile(np.asarray(center, dtype=np.float64), (n_cand, 1))

    if tr.cont_dims:
        lo, hi = tr.cont_box(center)
        u = _sobol_unit(n_cand, tr.dim, seed)
        for j in tr.cont_dims:
            X[:, j] = lo[j] + u[:, j] * (hi[j] - lo[j])

    if tr.int_dims:
        inc_lev = {j: _level_of(center[j], int(card[j])) for j in tr.int_dims}
        for i in range(n_cand):
            n_change = rng.integers(1, tr.Lh + 1)
            chosen = rng.choice(tr.int_dims, size=int(n_change), replace=False)
            for j in chosen:
                K = int(card[j])
                r = tr.step_radius(K)
                lo_l = max(0, inc_lev[j] - r)
                hi_l = min(K - 1, inc_lev[j] + r)
                new_l = int(rng.integers(lo_l, hi_l + 1))
                X[i, j] = _center_of(new_l, K)
    return _snap_integer_dims(X, card)


def _discrete_neighbors(center: np.ndarray, card: list[float]) -> np.ndarray:
    """All single-dim +/-1-level moves of the incumbent (explicit local search).
    Continuous dims fixed at the incumbent. Returns a snapped (m, dim) matrix."""
    int_dims = _int_dims_of(card)
    if not int_dims:
        return np.empty((0, len(card)), dtype=np.float64)
    rows = []
    for j in int_dims:
        K = int(card[j])
        lvl = _level_of(center[j], K)
        for dl in (-1, +1):
            nl = lvl + dl
            if 0 <= nl <= K - 1:
                x = np.asarray(center, dtype=np.float64).copy()
                x[j] = _center_of(nl, K)
                rows.append(x)
    if not rows:
        return np.empty((0, len(card)), dtype=np.float64)
    return _snap_integer_dims(np.vstack(rows), card)


# ---------------------------------------------------------------------------
# Certified-rank active subspace (Zahm-Marzouk). Over the continuous block we
# estimate H = E[(grad mu)(grad mu)^T] from finite differences of the surrogate
# posterior mean, then pick the rank r* by the trace-normalised tail rule
#     r* = min { r : sum_{i>r} lambda_i(H) / trace(H) <= 2 * eps }
# (kappa absorbed into eps so it is a dimensionless tolerance on unexplained
# gradient-information energy) and restrict continuous TR moves to span(V_r).
# ---------------------------------------------------------------------------
def _estimate_active_subspace(
    center: np.ndarray, tr: _IntTR, predict_mean: Callable[[np.ndarray], np.ndarray],
    eps: float = 0.05, n_anchor: int = 8, fd: float = 1e-3, seed: int = 0,
) -> tuple[np.ndarray, int]:
    """Return (V_r, r_star): top-r* eigenvectors over the continuous dims and the
    certified rank. ``predict_mean`` maps unit-cube rows -> posterior mean (n,)."""
    card = tr.card
    cont = _cont_dims_of(card)
    dc = len(cont)
    if dc <= 1:
        return np.eye(max(dc, 1)), max(dc, 1)

    rng = np.random.default_rng(seed)
    lo, hi = tr.cont_box(center)
    base = np.tile(np.asarray(center, dtype=np.float64), (n_anchor, 1))
    for j in cont:
        base[:, j] = lo[j] + rng.random(n_anchor) * (hi[j] - lo[j])

    rows = []
    for a in range(n_anchor):
        for j in cont:
            xp = base[a].copy()
            xp[j] = np.clip(xp[j] + fd, 0.0, 1.0)
            rows.append(xp)
            xm = base[a].copy()
            xm[j] = np.clip(xm[j] - fd, 0.0, 1.0)
            rows.append(xm)
    mu = np.asarray(predict_mean(np.asarray(rows, dtype=np.float64))).ravel()
    mu = mu.reshape(n_anchor, dc, 2)

    H = np.zeros((dc, dc), dtype=np.float64)
    for a in range(n_anchor):
        g = (mu[a, :, 0] - mu[a, :, 1]) / (2.0 * fd)
        H += np.outer(g, g)
    H /= n_anchor

    lam, V = np.linalg.eigh(H)
    order = np.argsort(lam)[::-1]
    lam = np.clip(lam[order], 0.0, None)
    V = V[:, order]
    total = lam.sum()
    if total <= 1e-300:
        return np.eye(dc), dc
    lam_n = lam / total
    thresh = 2.0 * eps
    r_star = dc
    for r in range(1, dc + 1):
        if lam_n[r:].sum() <= thresh:
            r_star = r
            break
    return V[:, :r_star], r_star


def _subspace_candidates(
    center: np.ndarray, tr: _IntTR, V_r: np.ndarray, cont: list[int],
    n_cand: int, seed: int,
) -> np.ndarray:
    """n_cand candidates with continuous dims perturbed only within span(V_r) (the
    certified active subspace), scaled by the TR length; integer dims via the same
    Hamming-ball ordinal moves as :func:`_tr_candidates`."""
    card = tr.card
    rng = np.random.default_rng(seed)
    X = np.tile(np.asarray(center, dtype=np.float64), (n_cand, 1))

    if cont and V_r.shape[1] > 0:
        r = V_r.shape[1]
        u = _sobol_unit(n_cand, r, seed)
        coords = (u - 0.5) * tr.length
        delta = coords @ V_r.T
        cc = np.asarray(center, dtype=np.float64)[cont]
        Xc = np.clip(cc[None, :] + delta, 0.0, 1.0)
        for k, j in enumerate(cont):
            X[:, j] = Xc[:, k]

    if tr.int_dims:
        inc_lev = {j: _level_of(center[j], int(card[j])) for j in tr.int_dims}
        for i in range(n_cand):
            n_change = rng.integers(1, tr.Lh + 1)
            chosen = rng.choice(tr.int_dims, size=int(n_change), replace=False)
            for j in chosen:
                K = int(card[j])
                rad = tr.step_radius(K)
                lo_l = max(0, inc_lev[j] - rad)
                hi_l = min(K - 1, inc_lev[j] + rad)
                new_l = int(rng.integers(lo_l, hi_l + 1))
                X[i, j] = _center_of(new_l, K)
    return _snap_integer_dims(X, card)


# ---------------------------------------------------------------------------
# Auto-regime router (keyed on integer cardinality).
# ---------------------------------------------------------------------------
def _route(card: list[float], tau_card: int = 4, b_cfg: int = 32) -> tuple[str, list[int], int]:
    """Return (regime, low_dims, n_split). LOW-card dims (cardinality <= tau_card)
    drive the split; n_split = product of their cardinalities gates the regime."""
    low = [j for j, c in enumerate(card) if np.isfinite(c) and int(c) <= tau_card]
    n_split = 1
    for j in low:
        n_split *= int(card[j])
    if n_split <= 1:
        return "pseudo_continuous", [], 1
    if n_split <= b_cfg:
        return "split_enumerate", low, n_split
    return "combinatorial_fallback", low, n_split


def _regime_candidate_pool(
    center: np.ndarray, tr: _IntTR, card: list[float], n_cand: int,
    seed: int, regime: str, low_dims: list[int],
) -> np.ndarray:
    """Build the candidate pool per the routed regime. Always returns a snapped
    (m, dim) matrix. Integer dims not in low_dims keep the Hamming-TR moves."""
    if regime != "split_enumerate":
        return _tr_candidates(center, tr, n_cand, seed)

    levels = [range(int(card[j])) for j in low_dims]
    configs = list(itertools.product(*levels))
    per = max(8, n_cand // len(configs))
    pools = []
    for ci, cfg in enumerate(configs):
        cand = _tr_candidates(center, tr, per, seed + 31 * ci + 1)
        for k, j in enumerate(low_dims):
            cand[:, j] = _center_of(int(cfg[k]), int(card[j]))
        pools.append(_snap_integer_dims(cand, card))
    return np.vstack(pools)


# ---------------------------------------------------------------------------
# MACE acquisition ensemble (read off TabPFN's predictive quantiles).
# MAXIMISATION here (the surrogate is fit on g = -y), so we MAXIMISE
# (EI, PI, UCB) — UCB = -LCB, EI/PI un-negated — and recommend off the Pareto
# front, exactly as HEBO's MACE does for its (LCB, -logEI, -logPI) minimisation.
# ---------------------------------------------------------------------------
def _mace_kappa(it: int, dim: int, upsi: float = 0.5, delta: float = 0.01) -> float:
    """HEBO's adaptive GP-UCB kappa schedule:
      kappa = sqrt(upsi * 2 * ((2 + d/2) * log(it) + log(3 * pi^2 / (3 * delta)))).
    HEBO uses it = number of observations so far. Guard it >= 1."""
    it = max(1, int(it))
    return float(np.sqrt(upsi * 2.0 * ((2.0 + dim / 2.0) * np.log(it)
                                       + np.log(3.0 * np.pi ** 2 / (3.0 * delta)))))


def _pareto_front_max(F: np.ndarray) -> np.ndarray:
    """Indices of the non-dominated rows of F (n, k) under MAXIMISATION of every
    column. O(n^2) but vectorised over columns -- fine for n ~ 1k."""
    F = np.asarray(F, dtype=np.float64)
    n = F.shape[0]
    nd = np.ones(n, dtype=bool)
    for i in range(n):
        ge = np.all(F >= F[i], axis=1)
        gt = np.any(F > F[i], axis=1)
        if np.any(ge & gt):
            nd[i] = False
    return np.where(nd)[0]


def _bar_quantiles(surrogate: TabPFNSurrogate, X_unit: np.ndarray) -> np.ndarray:
    """Sorted quantile matrix Q (m, len(_AGRID)) from TabPFN's bar predictive at the
    unit-cube candidates X_unit, via inverse-CDF interpolation of the piecewise-
    uniform bar distribution (the same predictive PFNs4BO's exact Bar-EI uses)."""
    dist = surrogate.predict_distribution(torch.as_tensor(X_unit, dtype=torch.float64))
    # TabPFN-v3 (tabpfn>=8) returns criterion.borders / logits as CUDA tensors;
    # move to CPU before the numpy interpolation (no-op for the vendored clone).
    borders = (
        torch.as_tensor(dist["criterion"].borders).detach().cpu().to(torch.float64).numpy()
    )
    logits = torch.as_tensor(dist["logits"]).detach().cpu().to(torch.float64)
    probs = torch.softmax(logits, dim=-1)
    if probs.ndim == 3 and probs.shape[0] == 1:
        probs = probs.squeeze(0)
    probs = probs.numpy()
    m, B = probs.shape

    cdf = np.concatenate([np.zeros((m, 1)), np.cumsum(probs, axis=1)], axis=1)  # (m, B+1)
    lower = borders[:-1]
    width = np.clip(borders[1:] - borders[:-1], 1e-12, None)
    ar = np.arange(m)
    Q = np.empty((m, _AGRID.size), dtype=np.float64)
    for k, a in enumerate(_AGRID):
        j = np.clip((cdf <= a).sum(axis=1) - 1, 0, B - 1)  # bin per row
        cdf_lo = cdf[ar, j]
        p = probs[ar, j]
        frac = np.where(p > 1e-12, (a - cdf_lo) / p, 0.0)
        Q[:, k] = lower[j] + frac * width[j]
    return np.sort(Q, axis=1)


def _mace_select(Q: np.ndarray, best_f: float, kappa: float, seed: int) -> int:
    """Pool-based MACE selection (MAXIMISATION). From the quantile matrix Q (m, M)
    and incumbent best_f, per candidate:
      EI  = mean_a max(0, Q_a - best_f)     (bar / Riemann expected improvement)
      PI  = mean_a 1[Q_a > best_f]          (probability of improvement)
      UCB = mean_a Q_a + kappa * std_a Q_a  (= -LCB, HEBO's GP-UCB objective)
    Take the Pareto-non-dominated set MAXIMISING (EI, PI, UCB) and return one
    selected row index — a seeded random pick off the front (HEBO recommends off
    the Pareto front); a single-point front returns that point."""
    EI = np.clip(Q - best_f, 0.0, None).mean(axis=1)
    PI = (Q > best_f).mean(axis=1)
    UCB = Q.mean(axis=1) + kappa * Q.std(axis=1)
    F = np.stack([EI, PI, UCB], axis=1)
    front = _pareto_front_max(F)
    rng = np.random.default_rng(seed)
    return int(front[rng.integers(len(front))]) if len(front) > 1 else int(front[0])


# ---------------------------------------------------------------------------
# Baselines.
# ---------------------------------------------------------------------------
class _TabPFNMACEBaseline(BaseBaseline):
    """Shared run loop for the three MACE-acquisition TabPFN methods.

    Subclasses set :pyattr:`strategy` (``"int_turbo"`` | ``"marzouk"`` |
    ``"regime"``) to choose the candidate-pool generator; everything else (frozen
    TabPFN surrogate, MACE acquisition, integer/Hamming TR, normalisation guard)
    is identical, so the three are honest ablations differing only in how the
    continuous block is searched.
    """

    family: ClassVar[str] = "pfn"
    strategy: ClassVar[str] = "int_turbo"

    # TabPFN-v3 is selected via ``model_path`` (a checkpoint path or ``"auto"``)
    # plus ``TABPFN_TOKEN`` for the license gate (see README). Default reads
    # ``TABPFN_MODEL_PATH`` from the env so cluster jobs can pin a local v3
    # checkpoint without touching code; ``None`` lets TabPFN pick its default.
    n_estimators: ClassVar[int] = 4         # ensemble members (BO accuracy plateaus ~4)
    n_candidates: ClassVar[int] = 512       # Sobol candidates scored per iteration
    regime_tau: ClassVar[int] = 4           # cardinality threshold for low-card dims
    regime_b_cfg: ClassVar[int] = 32        # config-budget gate for the split regime
    marzouk_eps: ClassVar[float] = 0.05     # tolerance on unexplained gradient energy

    # ------------------------------------------------------------------
    # Search-space encoding: original space <-> unit cube with a cardinality list.
    # ------------------------------------------------------------------
    def _build_card_and_bounds(self) -> tuple[list[float], list[tuple]]:
        """Return (card, dim_info). card[j] = inf for continuous, else #levels K.
        dim_info[j] = (var_type, lo, K) used by :meth:`_decode`."""
        card: list[float] = []
        dim_info: list[tuple] = []
        for var in self.search_space.variables:
            if var.var_type == "continuous":
                lo, hi = var.bounds
                card.append(float("inf"))
                dim_info.append(("continuous", float(lo), float(hi)))
            elif var.var_type == "integer":
                lo, hi = int(var.bounds[0]), int(var.bounds[1])
                K = hi - lo + 1
                card.append(float(K))
                dim_info.append(("integer", lo, K))
            elif var.var_type == "categorical":
                K = len(var.categories)
                card.append(float(K))
                dim_info.append(("categorical", 0, K))
            else:
                raise ValueError(f"Unsupported var_type: {var.var_type}")
        return card, dim_info

    @staticmethod
    def _decode(x_unit: np.ndarray, dim_info: list[tuple]) -> Tensor:
        """Map one unit-cube row to a point in the original mixed-variable space."""
        out = np.empty(len(dim_info), dtype=np.float64)
        for j, (vtype, lo, hk) in enumerate(dim_info):
            u = float(x_unit[j])
            if vtype == "continuous":
                hi = hk
                out[j] = lo + u * (hi - lo)
            else:  # integer / categorical: hk == K levels
                K = int(hk)
                out[j] = lo + _level_of(u, K)
        return torch.as_tensor(out, dtype=torch.float64)

    # ------------------------------------------------------------------
    # Normalisation guard.
    # ------------------------------------------------------------------
    @staticmethod
    def _standardize_guard(g_raw: np.ndarray) -> tuple[np.ndarray, float]:
        """Standardise the (negated) objective g = -y and read the incumbent from
        the SAME vector handed to the surrogate, so the MACE incumbent can never
        end up in a different space than the fit targets. Returns (gs, best_f)."""
        g_raw = np.asarray(g_raw, dtype=np.float64).ravel()
        mu, sd = g_raw.mean(), g_raw.std() + 1e-12
        gs = (g_raw - mu) / sd
        best_f = float(gs.max())
        assert abs((g_raw.max() - mu) / sd - best_f) < 1e-6, "normalisation guard violated"
        return gs.astype(np.float32), best_f

    def _fit_surrogate(self, X_unit: np.ndarray, gs: np.ndarray) -> TabPFNSurrogate:
        """Fit a frozen TabPFN on the snapped unit-cube inputs and standardised g.
        Integer dims are presented as snapped grid coordinates (the Hamming TR, not
        TabPFN's categorical pipeline, handles discreteness), matching our study."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        surrogate = TabPFNSurrogate(
            device=device, n_estimators=self.n_estimators, model_path=self.model_path,
        )
        surrogate.fit(
            torch.as_tensor(X_unit, dtype=torch.float64),
            torch.as_tensor(np.asarray(gs, dtype=np.float64), dtype=torch.float64),
        )
        return surrogate

    @property
    def model_path(self) -> str | None:
        import os

        return os.environ.get("TABPFN_MODEL_PATH")

    # ------------------------------------------------------------------
    # Candidate-pool generator (the only thing the three methods differ on).
    # ------------------------------------------------------------------
    def _candidate_pool(
        self, center: np.ndarray, tr: _IntTR, card: list[float],
        surrogate: TabPFNSurrogate, it: int,
    ) -> np.ndarray:
        seed = int(self.seed) + 1000 + it
        if self.strategy == "marzouk":
            cont = _cont_dims_of(card)
            if len(cont) <= 1:
                cands = _tr_candidates(center, tr, self.n_candidates, seed)
            else:
                def predict_mean(Q: np.ndarray) -> np.ndarray:
                    mu, _ = surrogate.predict(torch.as_tensor(Q, dtype=torch.float64))
                    return np.asarray(mu).ravel()

                V_r, _ = _estimate_active_subspace(
                    center, tr, predict_mean, eps=self.marzouk_eps,
                    seed=int(self.seed) + 500 + it,
                )
                cands = _subspace_candidates(center, tr, V_r, cont, self.n_candidates, seed)
        elif self.strategy == "regime":
            regime, low_dims, _ = _route(card, self.regime_tau, self.regime_b_cfg)
            cands = _regime_candidate_pool(
                center, tr, card, self.n_candidates, seed, regime, low_dims,
            )
        else:  # int_turbo
            cands = _tr_candidates(center, tr, self.n_candidates, seed)

        neigh = _discrete_neighbors(center, card)
        return np.vstack([cands, neigh]) if len(neigh) else cands

    # ------------------------------------------------------------------
    # Main run loop.
    # ------------------------------------------------------------------
    def run(self) -> BOResult:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        card, dim_info = self._build_card_and_bounds()
        dim = self.search_space.dim
        tr = _IntTR(dim, card)

        t_start = time.perf_counter()

        # ---- Init: Sobol over the unit cube, snapped to the integer lattice ----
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

            # Fit on standardised NEGATED y so MACE runs in maximisation space.
            g = -np.asarray(y_vals, dtype=np.float64)
            gs, best_f = self._standardize_guard(g)
            surrogate = self._fit_surrogate(X_unit, gs)

            center = X_unit[int(np.argmax(g))]  # incumbent (== argmin y) in unit cube
            pool = self._candidate_pool(center, tr, card, surrogate, it)

            kappa = _mace_kappa(len(y_vals), dim)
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
                },
            )

        X_all = torch.stack(X_rows, dim=0)
        y_all = torch.tensor(y_vals, dtype=torch.float64)
        result = self._make_result(X_all, y_all)
        log_final(self.wandb_run, result, optimal_value=self.optimal_value)
        return result


class TabPFNMarzoukMACEBaseline(_TabPFNMACEBaseline):
    """TabPFN + MACE + certified-rank active-subspace trust region (Zahm-Marzouk).

    The continuous TR moves are restricted to the top-r* eigen-subspace of the
    surrogate-gradient second-moment matrix, with r* picked by the tail-eigenvalue
    rule each iteration (a principled replacement for a fixed subspace dimension).
    """

    surrogate_label = "tabpfn_marzouk_mace"
    strategy = "marzouk"

    @property
    def name(self) -> str:
        return "tabpfn_marzouk_mace"


class TabPFNIntTuRBOMACEBaseline(_TabPFNMACEBaseline):
    """TabPFN + MACE + integer/Hamming trust region with discrete local search.

    Casmopolitan-style: continuous dims use a TuRBO box, integer/categorical dims
    a Hamming/ordinal trust region, plus explicit single-step neighbour moves.
    """

    surrogate_label = "tabpfn_int_turbo_mace"
    strategy = "int_turbo"

    @property
    def name(self) -> str:
        return "tabpfn_int_turbo_mace"


class TabPFNRegimeMACEBaseline(_TabPFNMACEBaseline):
    """TabPFN + MACE + auto-router over the int-TuRBO / split-enumerate strategies.

    A cheap per-iteration router tags low-cardinality integer dims and routes to:
    out-of-the-box int-TR (no low-card dims), per-config split-enumerate (small
    config set, one shared surrogate forward pass), or the int-TR fallback (large
    config set). Only the candidate pool changes; surrogate + MACE are identical.
    """

    surrogate_label = "tabpfn_regime_mace"
    strategy = "regime"

    @property
    def name(self) -> str:
        return "tabpfn_regime_mace"


__all__ = [
    "TabPFNIntTuRBOMACEBaseline",
    "TabPFNMarzoukMACEBaseline",
    "TabPFNRegimeMACEBaseline",
]
